"""Match a question with texts: BM25, and the rows, columns and headings a question names.

    scores = bm25(query, texts)
    scores = slice_scores(doc.slices, query)    # the sections and tables of one page
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache

from .models import Slice

K1, B = 1.2, 0.75
STOPWORDS = frozenset(
    "a an and are as at be by do does for from has have how i in is it of on or that the this to "
    "was were what when where which who whom why will with".split()
)


# --- BM25 -----------------------------------------------------------------------------


# Chinese and Japanese put no spaces between words, so each pair of neighbouring letters counts as one.
UNSPACED = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
# Vowel signs, as in Hindi or Tamil, belong to the word; "\\w" alone would cut it there.
WORD = re.compile("[\\w\u0300-\u036f\u0591-\u05c7\u064b-\u065f\u0900-\u0dff\u0e31-\u0e4e\u200c\u200d]+")


def _pairs(run: re.Match) -> str:
    text = run.group()
    return f" {' '.join(a + b for a, b in zip(text, text[1:])) or text} "


def tokenize(text: str) -> list[str]:
    words = WORD.findall(UNSPACED.sub(_pairs, text.lower()))
    return [w[:-1] if len(w) > 3 and w.endswith("s") and w[-2] != "s" else w for w in words]


def bm25(query: str, texts: Sequence[str]) -> list[float]:
    words = set(tokenize(query))
    terms = {w for w in words if w not in STOPWORDS} or words
    counts = [Counter(tokenize(text)) for text in texts]
    lengths = [sum(c.values()) for c in counts]
    average = sum(lengths) / len(lengths) if lengths else 0
    scores = [0.0] * len(texts)
    for term in sorted(terms):
        containing = sum(1 for c in counts if term in c)
        if not containing:
            continue
        idf = math.log(1 + (len(texts) - containing + 0.5) / (containing + 0.5))
        for i, count in enumerate(counts):
            if tf := count[term]:
                norm = K1 * (1 - B + B * lengths[i] / average)
                scores[i] += idf * tf * (K1 + 1) / (tf + norm)
    return scores


DATE_WORDS = frozenset(
    "january february march april may june july august september october november december".split()
)
MONTHS = {word[:3] for word in DATE_WORDS}


def _is_date_word(word: str) -> bool:
    return word in DATE_WORDS or bool(re.fullmatch(r"\d\d?|(?:19|20)\d\d", word))


def _name_words(text: str) -> set[str]:
    """Words to compare names by, with "inventories" and "inventory" as one."""
    if not text.isascii():  # "Peña" and "Pena" are one name
        text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    words = set(tokenize(text)) - STOPWORDS
    return {word[:-2] + "y" if word.endswith("ie") else word for word in words}


ASIDE = re.compile(r"\([^)]*\)|\[[^\]]*\]|[*†‡§]|(?<=[a-zà-ÿ]{3})[A-Z]{3}\b")  # "Japan (JPN)*", "Inventories [4]", "Ana FernFER"
PERIOD = frozenset("fiscal year quarter month ended total amount".split())  # "Fiscal year 2023" alone names no figure
NAME_WORDS = 10  # a cell with more words is a description, not a name


EVENTS = {  # how a page says it: the word that stands for all of them
    "founded": "founding foundation established establishment formed formation created creation",
    "opened": "opening inaugurated inauguration open",
    "born": "birth",
    "died": "death die dies",
    "invented": "invention invent",
    "discovered": "discovery discover",
    "built": "build constructed",
    "sank": "sink sinking sunk",
    "launched": "launch launching",
    "dedicated": "dedication",
}
ALIKE = {  # other words that a question and a page use for the same thing
    "awarded": "award prize laureate",
    "counsel": "lawyer attorney",
    "poor": "indigent",
    "provided": "supplied",
}
SAME = {
    word: main for main, words in (EVENTS | ALIKE).items() for word in (main, *words.split())
}


def _words(text: str) -> set[str]:
    """Words to compare, with "birth" and "born" as one."""
    return {SAME.get(word, word) for word in _name_words(text)}


def _names(row: str) -> list[set[str]]:
    """The words of each cell that names something."""
    found = []
    for cell in row.split(" | "):
        words = _words(ASIDE.sub(" ", cell)) or _words(cell)
        words = words - {"total"} or words  # "Total net revenues" is what "net revenues" asks for
        if len(words) <= NAME_WORDS and any(
            re.search(r"[^\W\d_]", word) and not _is_date_word(word) and word not in PERIOD for word in words
        ):
            found.append(words)
    return found


@lru_cache(50_000)
def _stem(word: str) -> str:
    """The start of a word, so that "orthodoxy" finds "orthodox" and "opening" finds "opened"."""
    if word in SAME or "_" in word:  # MAX_FRAME_SIZE is a name of its own
        return SAME.get(word, word)
    return re.sub(r"(?<=\w{4})(?:ing|ed|er|or)$", "", word)[:6]


def _stems(text: str) -> list[str]:
    return [_stem(word) for word in tokenize(text)]


def is_named(heading: str, query: str) -> bool:
    """True if the question holds every word of a heading, apart from its number."""
    words = _words(re.sub(r"^[\d.]+\s", "", heading))
    return bool(words) and words <= _words(query)


def named_rows(rows: Sequence[str], query: str) -> dict[int, set[str]]:
    """Rows with a cell whose whole name is in the question: row number -> the words they share.

    "Total assets" is left out if "Total current assets" was asked for and found.
    """
    asked = _words(query)
    found = {}
    for number, row in enumerate(rows):
        if len({cell.strip() for cell in row.split(" | ") if cell.strip()}) < 2:
            continue  # a title that runs across the table
        names = [name for name in _names(row) if name <= asked]
        if names:
            found[number] = max(names, key=len)
    every = {frozenset(name) for name in found.values()}
    return {n: name for n, name in found.items() if not any(name < other for other in every)}


# --- places in a ranking ---

ORDINALS = {word: n for n, word in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split(), 1
)} | {"winner": 1, "champion": 1, "runner-up": 2, "runner up": 2, "runners-up": 2}
PLACE = re.compile(  # small letters only: "First Division" is a name
    r"\b(?:(runners?[- ]up|winner|champion)\b|(" + "|".join([*list(ORDINALS)[:12], r"\d{1,2}(?:st|nd|rd|th)"]) + r")"
    r"(?=\s*(?:[?.,;:)]|$)|[- ](?:plac|position|spot|rank|finish|overall|in\b|and\b|from\b|to\b|on\b|at\b|with\b"
    r"|most\b|highest\b|largest\b|biggest\b|best\b)))"
)
BOTTOM = re.compile(r"\b(?:finish\w*|came|plac\w+|rank\w*|was|were|in) (?:dead )?last(?! (?:year|season|week|month)\b)|\blast[- ]place|\bbottom\b", re.I)
THING = r"(?:the )?([A-ZÀ-Þ][\w'’.-]*(?: [A-ZÀ-Þ][\w'’.-]*)*)"
NEXT_TO = re.compile(rf"\b(?:(?:finish|plac|rank)\w*|came|was|directly|immediately|just|right) (?:\w+ )?(?:ahead of|in front of|above|behind|below|after|before) {THING}")
BETWEEN = re.compile(rf"\b(?:(?:finish|plac|rank)\w*|came|was) (?:\w+ )?between {THING} and {THING}")
PLACE_COLUMN = re.compile(r"\W*(?:pos(?:ition)?|place?|pl|rank(?:ing)?|rk|standing)?\W*", re.I)
MOST_BETWEEN = 10  # rows


def _places(rows: Sequence[str]) -> dict[int, int]:
    """Row number -> place, for a table whose first or second column counts 1, 2, 3."""
    cells = [row.split(" | ") for row in rows]
    for column in (0, 1):
        found: dict[int, int] = {}
        for number, row in enumerate(cells):
            place = re.fullmatch(r"[=T]?(\d{1,3})(?:st|nd|rd|th)?[.=]?", row[column].strip()) if len(row) > column + 1 else None
            if place and (not found and place[1] == "1" or found and 0 <= int(place[1]) - max(found.values()) <= 3):
                found[number] = int(place[1])
        start = min(found, default=0)
        if start and len(set(found.values())) > 2 and PLACE_COLUMN.fullmatch(cells[start - 1][column]):
            return found
    return {}


def placed_rows(rows: Sequence[str], query: str) -> set[int]:
    """The rows at the place a question asks for in words, such as "third" or "directly ahead of X".

    One place comes with the rows next to it. The column names are included.
    """
    asked = {ORDINALS.get(word) or int(re.sub(r"\D", "", word) or 2) for pair in PLACE.findall(query) for word in pair if word}
    between = BETWEEN.search(query)
    beside = between or NEXT_TO.search(query)
    bottom = BOTTOM.search(query)
    if not (asked or beside or bottom) or not (places := _places(rows)):
        return set()
    numbers = list(places)
    if beside:
        cells = {n: [_name_words(ASIDE.sub(" ", cell)) for cell in rows[n].split(" | ")] for n in numbers}
        spots = []
        for name in map(_name_words, beside.groups()):
            spots += [spot for spot, n in enumerate(numbers) if any(name <= cell for cell in cells[n])][:1]
        if len(spots) < len(beside.groups()):
            return set()
        if between and max(spots) - min(spots) < MOST_BETWEEN:
            spots = list(range(min(spots), max(spots) + 1))
    else:
        spots = [spot for spot, n in enumerate(numbers) if places[n] in asked]
        spots += [len(numbers) - 1] * bool(bottom)
    if len(spots) == 1:
        spots = [spot for spot in range(spots[0] - 1, spots[0] + 2) if 0 <= spot < len(numbers)]
    head = range(min(numbers[0], 3))
    return {*head, *(numbers[spot] for spot in spots)} if spots else set()


KINDS = [  # what a question asks for, and how a text that holds such an answer looks
    (re.compile(r"\b(?:when|what (?:year|date|day)|which year|birth|born|year|date)\b", re.I), re.compile(r"\b(?:1\d|20)\d\d\b")),
    (re.compile(r"\bhow (?:tall|high|long|deep|wide|far|fast|heavy|hot|cold)\b|\b(?:height|length|depth|width|weight|speed) of\b", re.I),
     re.compile(r"\d\s?(?:°|%|(?:[kcm]?m|ft|mi|kg|g|lb|mph|met(?:er|re)s?|feet|miles?|inch(?:es)?|kilo\w+|tonn?e?s?|pounds?"
                r"|seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b)", re.I)),
    (re.compile(r"\bhow (?:many|much|old|big|large)\b|\b(?:price|cost)s?\b", re.I), re.compile(r"\d")),
]


def holds_kind(text: str, query: str) -> bool:
    """True if a text has the kind of thing asked for: a year for "when", a number for "how tall"."""
    return any(asks.search(query) and gives.search(text) for asks, gives in KINDS)


def lacks_kind(text: str, query: str) -> bool:
    """True if the question asks for a year, a measure or a number and the text has none."""
    asked = [gives for asks, gives in KINDS if asks.search(query)]
    return bool(asked) and not any(gives.search(text) for gives in asked)


def line_scores(lines: Sequence[str], query: str) -> list[float]:
    """How much of the question each line shares. Words few lines have count more."""
    asked = set(map(_stem, _name_words(query)))
    words = [set(_stems(line)) for line in lines]
    counts = Counter(word for line in words for word in line & asked)
    weights = {word: math.log(1 + len(lines) / count) for word, count in counts.items()}
    extra = max(weights.values(), default=0)
    return [
        sum(weights[word] for word in shared) + (extra if shared and holds_kind(line, query) else 0)
        for line, shared in ((line, found & asked) for line, found in zip(lines, words))
    ]


def named_columns(header: str, query: str) -> set[str]:
    """The words of all column names that stand in the question in full."""
    asked = _words(query)
    return set().union(*(name for name in _names(header) if name <= asked))


def _dates(text: str) -> set[str]:
    """Days, months and years, with "December" and "Dec" as one."""
    words = {word[:3] if word[:3] in MONTHS else word for word in tokenize(text) if word.isalnum()}
    return {word for word in words if word in MONTHS or _is_date_word(word)}


def _word_weights(texts: Sequence[set[str]], query: str) -> dict[str, float]:
    """The words of the question without dates. Words few texts have count more."""
    asked = _words(query)
    asked = {word for word in asked if not _is_date_word(word)} or asked
    counts = {word: sum(word in text or word[:-1] + "ie" in text for text in texts) for word in asked}
    return {word: math.log(1 + len(texts) / count) if count else 1.0 for word, count in counts.items()}


BREAKDOWN = re.compile(
    r"\bsegments?\b|\bgeograph|\bby (?:region|country|product|category)|\bquarterly\b|\bpro forma\b|\breconciliation"
    r"|\bparent company\b|\bdisaggregat", re.I
)
STATEMENT = re.compile(r"\bconsolidated (?:condensed )?(?:statements?|balance sheets?|results)\b", re.I)


def table_score(item: Slice, query: str, weights: dict[str, float] | None = None) -> float:
    """0 to 4.5: how well a table's row names, title, columns and dates match the question.

    Long tables lose out in BM25, though one row may be exactly what was asked for.
    """
    if item.kind != "table":
        return 0.0
    weights = weights or _word_weights([], query)
    whole = sum(weights.values()) or 1

    def match(name: str) -> float:
        named = _words(ASIDE.sub(" ", name))
        shared = named & weights.keys()
        return len(shared) / len(named) * sum(weights[word] for word in shared) / whole if named else 0

    lines = item.text.split("\n")
    if len({cell.strip() for cell in lines[0].split(" | ")}) < 2 and len(lines) > 1:
        lines[0] = ""  # a title across the whole table, as over a box of facts, names no column
    score = match(item.title)
    rows = set().union(*named_rows(lines[1:], query).values())
    columns = named_columns(lines[0], query)
    if rows or len(columns) > 1:
        named = (rows | columns) & weights.keys()
        score += (3 if rows else 1.5) * sum(weights[word] for word in named) / whole
    else:
        score = score / 2 + max(match(line.split(" | ")[0]) for line in lines)
    if score and (dates := _dates(query)):
        top = _dates("\n".join((item.title, *lines[:3])))
        score += len(dates & top) / len(dates) / 2
    if BREAKDOWN.search(item.title) and not BREAKDOWN.search(query):
        score *= 0.6  # the asked total is in the main statement, not in its parts
    elif rows and STATEMENT.search(item.title):
        score += 0.4
    return score


def slice_scores(slices: Sequence[Slice], query: str, full_query: str = "") -> list[float]:
    """Word match from 0 to 1, plus table_score, which gets the question in full.

    The top heading is left out: every slice shares it, so it would only favour short ones.
    """
    words = [tokenize("\n".join((*item.path[1:], item.text))) for item in slices]
    scores = bm25(" ".join(_stems(query)), [" ".join(map(_stem, found)) for found in words])
    best = max(scores, default=0)
    full_query = full_query or query
    weights = _word_weights([{SAME.get(word, word) for word in found} for found in words], full_query)
    return [
        score / best + table_score(item, full_query, weights) if best else 0.0
        for score, item in zip(scores, slices)
    ]


def rank_slices(slices: Sequence[Slice], query: str) -> list[Slice]:
    """Best match first. Ties keep page order."""
    scores = slice_scores(slices, query)
    order = sorted(range(len(slices)), key=lambda i: -scores[i])
    return [slices[i] for i in order]
