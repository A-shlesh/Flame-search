"""Reorder a page's best slices with a small local model that reads question and text together.

    slices = order_slices(doc.slices, query)

Get the model once with `python -m engine.rerank` (23 MB, runs on the CPU, nothing leaves this
computer). Without it, or when time runs out, the order of rank_slices stays.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
import time
import unicodedata
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import httpx

from .extract import sentence_ends
from .models import Slice
from .registers import FIGURE
from .sources import names
from .rank import (
    FIGURES,
    MAIN_TABLE,
    UNIT_PRICE,
    STOPWORDS,
    answer_score,
    figures_score,
    is_named,
    line_scores,
    named_columns,
    named_rows,
    placed_rows,
    slice_scores,
    tokenize,
)

log = logging.getLogger("engine")

FOLDER = Path(__file__).resolve().parent.parent / "models"
SOURCE = (
    "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/resolve/"
    "233902d25c440f23af6f7d6e94d2946bac0bee0a/"
)
FILES = {  # name here -> (name there, SHA-256)
    "reranker.onnx": (
        "onnx/model_quint8_avx2.onnx",
        "c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9",
    ),
    "vocab.txt": (
        "vocab.txt",
        "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    ),
}
BEST = 30  # how many slices the model reads
PARTS, LONGER = 3, 12  # it reads up to PARTS parts of the LONGER best slices, one of the rest
BATCH = 6
SECONDS = 0.4
QUERY_TOKENS, TOTAL_TOKENS = 32, 96
PASSAGE_CHARS = 240


# --- words to numbers, as the model was trained ---


CHINESE = re.compile("[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")  # each character is a word


def _split_words(text: str) -> list[str]:
    """Words without accents, and every punctuation mark on its own."""
    spaced = []
    for char in unicodedata.normalize("NFD", text.lower()):
        kind = unicodedata.category(char)
        if char.isspace():
            spaced.append(" ")
        elif kind[0] == "P" or char in "$+<=>^`|~" or CHINESE.match(char):
            spaced.append(f" {char} ")
        elif kind[0] != "C" and kind != "Mn" and char != "\ufffd":
            spaced.append(char)
    return "".join(spaced).split()


class _Vocabulary:
    def __init__(self, path: Path):
        lines = path.read_text(encoding="utf-8").splitlines()
        self._ids = {word: number for number, word in enumerate(lines)}
        self.start, self.end = self._ids["[CLS]"], self._ids["[SEP]"]
        self._word = lru_cache(50_000)(self._split_word)

    def encode(self, text: str, limit: int) -> list[int]:
        found: list[int] = []
        for word in _split_words(text):
            found.extend(self._word(word))
            if len(found) >= limit:
                break
        return found[:limit]

    def _split_word(self, word: str) -> tuple[int, ...]:
        """The longest known pieces from left to right, or "unknown" if any part is not known."""
        pieces, start = [], 0
        while start < len(word):
            for end in range(len(word), start, -1):
                piece = self._ids.get(("##" if start else "") + word[start:end])
                if piece is not None:
                    pieces.append(piece)
                    start = end
                    break
            else:
                return (self._ids["[UNK]"],)
        return tuple(pieces)


# --- the model ---


class _Model:
    def __init__(self):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2  # many pages are inspected at once
        options.log_severity_level = 3
        self._words = _Vocabulary(FOLDER / "vocab.txt")
        self._session = onnxruntime.InferenceSession(
            str(FOLDER / "reranker.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def score(self, query: str, texts: Sequence[str], deadline: float) -> list[float]:
        """One score per text, in order. Shorter than `texts` if time runs out."""
        import numpy

        asked = [self._words.start, *self._words.encode(query, QUERY_TOKENS), self._words.end]
        scores: list[float] = []
        slowest = 0.0
        for start in range(0, len(texts), BATCH):
            began = time.monotonic()
            if began + slowest > deadline:
                break
            room = TOTAL_TOKENS - len(asked) - 1
            rows = [
                [*self._words.encode(text, room), self._words.end]
                for text in texts[start : start + BATCH]
            ]
            width = len(asked) + max(map(len, rows))
            ids, mask, kinds = (numpy.zeros((len(rows), width), numpy.int64) for _ in range(3))
            for i, row in enumerate(rows):
                size = len(asked) + len(row)
                ids[i, :size] = asked + row
                mask[i, :size] = 1
                kinds[i, len(asked) : size] = 1
            inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": kinds}
            scores.extend(self._session.run(None, inputs)[0][:, 0].tolist())
            slowest = max(slowest, time.monotonic() - began)
        return scores


_loading = threading.Lock()


@lru_cache(1)
def _load() -> _Model | None:
    try:
        return _Model()
    except Exception as exc:  # no file, no onnxruntime, or a processor it can't use
        log.warning("Reranker is off (%s). Run: python -m engine.rerank", type(exc).__name__)
        return None


def model() -> _Model | None:
    with _loading:
        return _load()


# --- what the model reads of a slice ---


def passages(item: Slice, query: str) -> list[str]:
    """The parts of a slice that share most with the question, best first."""
    if item.kind == "table" and (rows := named_rows(item.text.split("\n"), query)):
        lines = item.text.split("\n")
        return ["\n".join((item.title, lines[0], *(lines[n] for n in rows if n)))]
    lines = [part for line in item.text.splitlines() for part in pieces(line)]
    shared = line_scores(lines, query)
    title = item.path[-1] if len(item.path) > 1 else ""
    found: list[str] = []
    read: set[int] = set()
    for best in sorted(range(len(lines)), key=lambda i: -shared[i]):
        if best in read:
            continue
        first = last = best
        size = len(lines[best])
        while size < PASSAGE_CHARS and (first > 0 or last + 1 < len(lines)):
            grow_down = last + 1 < len(lines) and (
                first == 0 or shared[last + 1] >= shared[first - 1]
            )
            first, last = (first, last + 1) if grow_down else (first - 1, last)
            size += len(lines[last if grow_down else first])
        read.update(range(first, last + 1))
        found.append("\n".join(filter(None, (title, *lines[first : last + 1]))))
        if len(found) == PARTS or item.kind != "section":
            break
    return found or [title]


def pieces(line: str) -> list[str]:
    if len(line) <= PASSAGE_CHARS:
        return [line]
    ends = [0, *sentence_ends(line), len(line)]
    return [line[start:end].strip() for start, end in zip(ends, ends[1:]) if end > start]


# --- the order of a page ---

CITATION = re.compile(  # "536 F.3d 853 (8th Cir. 2008)", "No. 22-451"
    r"\b\d+\s+(?:[A-Z]\w*\.\s?)+(?:\d[a-z]+\s)?\s?\d+(?:,\s*\d+)*\s*(?:\([^)]*\d{4}\))?"
    r"|\bNo\.\s*[\d-]+"
)
LINK_LISTS = re.compile(
    r"(?:references|external links|see also|further reading|bibliography|works cited|citations"
    r"|related (?:links|articles|pages|posts))\W*(?:\[edit\])?$",
    re.I,
)
PARTIAL = re.compile(r"\bqualif|\bgroup (?:stage|[a-l]\b)", re.I)  # only a part of a tournament
COURT_WORDS = re.compile(r"majority|opinions?|holdings?|rules?|rulings?", re.I)
ASIDES = re.compile(r"\brejected (?:ideas?|alternatives?|proposals?)\b", re.I)
NOTES = re.compile(
    r"fine print|important|.*\bexamples?\b.*|(?:foot)?notes?|faqs?|frequently asked .*|examples?\b.*|how (?:to|can|do) .*|legacy .*", re.I
)
NEW_WORDS = 5
# Taken off the score of side content, of text around a court's opinion, and of empty words.
SIDEBAR = re.compile(
    r"(?:recent|latest|related|more|other|popular|trending) (?:news|posts?|articles?|topics?|stories|entries|releases)"
    r"|news|you may also like|table of contents|contents|share this.*", re.I
)
MINOR, SUMMARY, EMPTY = 0.6, 0.9, 9.0
PRICED = 1.5  # added to a text on a pricing page that gives a price for each unit
ROW = 0.8  # what a row named in the question counts at least, as part of the question it shares
CELL = 0.4  # added to a table where both the row and the column are named
NAMED = 0.4  # added to a section whose heading is part of the question
PLACED = 3.0  # added to a ranking that has the place asked for
MAIN_RANKING = 0.3  # and to the first of them on a page, before those of teams or makers
LATER = 0.1  # taken off each further table of prices or limits: the main one comes early


def is_sidebar(item: Slice) -> bool:
    """True for a list of other pages, such as "Recent News"."""
    if len(item.path) < 2 or not SIDEBAR.fullmatch(item.path[-1].strip()):
        return False
    return not set(tokenize(item.path[-1])) <= set(tokenize(item.path[0]))  # else a page of news


def _says_nothing_new(item: Slice, page_title: str = "") -> bool:
    """True if a slice only repeats its headings or a citation, or lists links."""
    if item.kind != "section":
        return False
    if any(LINK_LISTS.match(heading) for heading in item.path[1:]):
        return True
    known = set(tokenize(" ".join((page_title, *item.path)))) | STOPWORDS
    new = [word for word in tokenize(CITATION.sub(" ", item.text)) if word not in known]
    return len(new) < NEW_WORDS and not any(word.isdigit() for word in new)


def narrow(query: str, page_title: str) -> str:
    """The question without its citation and the page's own name, which fit every slice."""
    title = set(tokenize(page_title)) - STOPWORDS
    words = re.sub(CITATION, " ", query).split()
    if re.search(r"\bv\.? ", query):  # words about the ruling that it doesn't use itself
        words = [word for word in words if not COURT_WORDS.fullmatch(word)]
    left = [word for word in words if not title & set(tokenize(word))]
    asked = set(tokenize(" ".join(left))) - STOPWORDS
    return " ".join(left) if len(asked) > 2 else query


DELIVERED = re.compile(r"\bdelivered the (?:unanimous )?opinion\b", re.I)
OPINION = re.compile(r"\bopinion of the court\b", re.I)
SEPARATE = re.compile(r"\b(?:dissenting|concurring|dissents?|concurrence)\b", re.I)


JUDGE = re.compile(r"\bjustice\b.{0,60}\b(?:dissenting|concurring)\b", re.I)


def _shares(texts: Sequence[str], query: str) -> list[float]:
    """0 to 1: how much of the question the best sentence of each text shares."""
    parts = [(n, piece) for n, text in enumerate(texts) for line in text.split("\n") for piece in pieces(line)]
    scores = line_scores([piece for _, piece in parts], query)
    top = max(scores, default=0) or 1
    found = [0.0] * len(texts)
    for (n, _), score in zip(parts, scores):
        found[n] = max(found[n], score / top)
    return found


def _outside_opinion(slices: Sequence[Slice], query: str) -> list[bool]:
    """For a question about a court's opinion: which slices are a summary or a dissent.

    Ideas a proposal rejected stand outside too.
    """
    outside = [any(ASIDES.search(step) for step in item.path) for item in slices]
    if not re.search(r"\bopinion\b", query, re.I):
        return outside
    texts = [f"{item.path[1:]} {item.text}" for item in slices]
    starts = [i for i, text in enumerate(texts) if DELIVERED.search(text)]
    starts = starts or [i for i, text in enumerate(texts) if OPINION.search(text)]
    apart = False
    for i, item in enumerate(slices):
        lines = [line for line in item.text.split("\n") if len(line) < 100]
        named = any(SEPARATE.search(step) for step in item.path[1:])
        begins = SEPARATE.search(item.text.split("\n", 1)[0][:100])
        outside[i] = apart or named or bool(begins) or bool(starts) and i < starts[0]
        apart = apart or any(JUDGE.search(line) for line in lines) and (not starts or i > starts[0])
    return outside


def order_slices(slices: Sequence[Slice], query: str) -> list[Slice]:
    return [found.item for found in score_slices(slices, query)]


class Scored(NamedTuple):
    score: float
    item: Slice
    part: str  # the lines that fit the question best, or "" if they were not looked at


LISTED = 2.0  # for the list that has the asked row and column, over a box that mentions both
REPORTED = 1.0  # for the table a company states its results in, over prose about them
RESULTS = re.compile(
    r"\b(?:income statements?|balance sheets?|statements? of (?:consolidated )?(?:income|operations|earnings|cash flows|financial position)"
    r"|results of operations|(?:selected|summary) (?:\w+ )?(?:financial )?(?:data|results|information))\b", re.I)
SEGMENT = re.compile(r"\bsegments?\b", re.I)


def _is_list_of_asked(item: Slice, query: str) -> bool:
    """True for a table with an asked column and a row on the asked name, not a box that only mentions both."""
    lines = item.text.split("\n")
    if item.kind != "table" or len(lines) < 5 or lines[0].count(" | ") < 3 or not named_columns(lines[0], query):
        return False
    asked = {word for name in names(query) for word in tokenize(name)}
    for line in lines[1:]:
        cells = line.split(" | ")
        figures = sum(bool(re.fullmatch(r"[+−-]?\d[\d.,]*", cell.strip())) for cell in cells)
        if figures < 3 or 2 * figures < len(cells) - 1:
            continue  # a bracket or a calendar, not a list of figures
        for cell in cells[:3]:
            words = set(tokenize(re.sub(r"[*†‡]|\(.*?\)|\[.*?\]", "", cell)))
            if words and words <= asked and not all(word.isdigit() for word in words):
                return True
    return False


def _states_result(item: Slice, query: str) -> bool:
    """True for a main table of a company's report that has the asked row, of a segment only if asked."""
    title = " ".join(item.path[-2:] + (item.title,))
    return bool(
        item.kind == "table" and FIGURE.search(query) and RESULTS.search(title)
        and (SEGMENT.search(title) if SEGMENT.search(query) else  # its rows are the segments' names
             not SEGMENT.search(title) and named_rows(item.text.split("\n")[1:], query))
    )


def best_told(hits: Sequence, query: str) -> list:
    """The web search's results, the one whose passage answers best first."""
    if len(hits) < 2 or not (reader := model()):
        return list(hits)
    try:
        scores = reader.score(query, [f"{hit.title}. {hit.snippet[:900]}" for hit in hits], time.monotonic() + 1)
    except Exception as exc:
        log.error("Reranking failed: %s", type(exc).__name__)
        return list(hits)
    if len(scores) < len(hits):
        return list(hits)
    return [hits[n] for n in sorted(range(len(hits)), key=lambda n: 0.4 * n - scores[n])]


def score_slices(slices: Sequence[Slice], query: str, page_title: str = "") -> list[Scored]:
    """Best match first: word match, matching table rows and the model's reading together."""
    deadline = time.monotonic() + SECONDS
    asked, query = query, narrow(query, slices[0].path[0] if slices and slices[0].path else "")
    scores = slice_scores(slices, query, asked)
    order = sorted(range(len(slices)), key=lambda i: -scores[i])
    best = order[:BEST]
    found = {i: passages(slices[i], query) for i in best}
    read = [(i, found[i][0]) for i in best]
    read += [(i, text) for i in best[:LONGER] for text in found[i][1:]]
    readings: list[float] = []
    if len(best) > 1 and query.strip() and (reader := model()):
        try:
            readings = reader.score(query, [text for _, text in read], deadline)
        except Exception as exc:
            log.error("Reranking failed: %s", type(exc).__name__)
    shares = _shares([text for _, text in read], query)
    parts: dict[int, tuple[float, str]] = {}  # the best part of each slice and its worth
    for number, (i, text) in enumerate(read):
        rows = slices[i].kind == "table" and named_rows(text.split("\n")[1:], asked)
        told = answer_score(text, asked)
        worth = told + max(shares[number], ROW * bool(rows))
        worth += ROW * (bool(rows) and told > 0)  # such as "Opened | 30 June 1894"
        if rows and named_columns(text.split("\n")[1], asked):
            worth += CELL
        if number < len(readings):
            worth += 1 / (1 + math.exp(-readings[number] / 3))
        if i not in parts or worth > parts[i][0]:
            parts[i] = worth, text
    for i, (worth, _) in parts.items():
        scores[i] += worth
    outside = _outside_opinion(slices, asked)
    figures = [figures_score(item, asked, page_title) for item in slices]
    priced = re.search(r"\bpricing\b", page_title, re.I) and max(figures, default=0) < MAIN_TABLE
    whole = re.search(r"\bfinal standings\b|\boverall\b|\ball rounds\b", asked, re.I)
    # Examples give way to the real prices and limits, unless only they name a price.
    noted = FIGURES.search(f"{asked} {page_title}") and (not priced or any(
        UNIT_PRICE.search(item.text) for item in slices if not any(map(NOTES.fullmatch, item.path[1:]))
    ))
    tables = rankings = 0
    for i, item in enumerate(slices):
        if figures[i] and (figures[i] >= MAIN_TABLE or max(figures) < MAIN_TABLE):
            scores[i] += max(figures[i] - LATER * tables, 0)
            tables += 1
        elif figures[i]:
            scores[i] -= SUMMARY  # it belongs to another product
        if priced and item.kind == "section" and UNIT_PRICE.search(item.text):
            scores[i] += PRICED
        first_line = item.text.split("\n", 1)[0]
        if whole and any(map(PARTIAL.search, item.path)) and "final" not in first_line.lower():
            scores[i] -= SUMMARY
        if noted and any(NOTES.fullmatch(step) for step in item.path[1:]):
            scores[i] -= SUMMARY
        aside = item.minor or is_sidebar(item)
        scores[i] -= MINOR * aside + SUMMARY * outside[i]
        if len(item.path) > 1 and len(item.path[-1].split()) > 1 and is_named(item.path[-1], asked):
            scores[i] += NAMED
        scores[i] -= EMPTY * _says_nothing_new(item, page_title)
        scores[i] += REPORTED * _states_result(item, asked)
        scores[i] += LISTED * _is_list_of_asked(item, asked)
        if item.kind == "table" and placed_rows(item.text.split("\n"), asked):
            scores[i] += PLACED + MAIN_RANKING * (not rankings)
            rankings += 1
    order = sorted(order, key=lambda i: -scores[i])
    return [Scored(scores[i], slices[i], parts[i][1] if i in parts else "") for i in order]


# --- getting the model ---


def download() -> None:
    FOLDER.mkdir(exist_ok=True)
    for name, (source, digest) in FILES.items():
        path = FOLDER / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        body = httpx.get(SOURCE + source, follow_redirects=True, timeout=120).raise_for_status().content
        if hashlib.sha256(body).hexdigest() != digest:
            raise SystemExit(f"{name} is not the expected file. Nothing was saved.")
        path.write_bytes(body)
    print("The reranker is ready.")


if __name__ == "__main__":
    download()
