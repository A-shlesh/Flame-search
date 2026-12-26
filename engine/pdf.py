"""Turn a PDF into slices, each with its page number.

    doc = read_pdf(page, deadline, slice_id)

A separate process (pdf_worker.py) reads the file, so a broken or huge PDF can always be
stopped. A page's slices depend only on the pages before it and the one after it. So they
get the same IDs even when time ran out further on, and /open need not read the whole file.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .extract import (
    NOTICE,
    PARAGRAPH_LEVEL,
    Block,
    SliceBuilder,
    heading_line,
    paragraph_number,
    parse_date,
    visible_date,
)
from .models import Document, EngineError, FetchedPage

BEFORE = 2  # earlier pages used to spot repeated lines and the normal letter size
AHEAD = 1  # pages that must be read after a page before its slices are final
MARGIN = 0.1  # part of the page height where headers and footers stand

# --- running the reader ---

_slots = threading.BoundedSemaphore(2)  # PDF processes at once
ERRORS = {
    "password": "This PDF is password-protected.",
    "damaged": "This PDF is damaged or incomplete and can't be read.",
}


def _run(raw: bytes, last_page: int, deadline: float) -> bytes:
    """What the reader wrote before the deadline. It is always ended by then."""
    if not _slots.acquire(timeout=max(deadline - time.monotonic(), 0)):
        raise TimeoutError
    try:
        done = subprocess.run(  # kills the process and waits for it if time runs out
            [sys.executable, "-m", f"{__package__}.pdf_worker", str(last_page)],
            input=raw,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=max(deadline - time.monotonic(), 0.01),
            cwd=Path(__file__).parent.parent,
            env={k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "LANG")},
        )
        return done.stdout
    except subprocess.TimeoutExpired as exc:
        return exc.stdout or b""
    finally:
        _slots.release()


def _read_pages(page: FetchedPage, last: int, deadline: float) -> tuple[dict, list[dict], int]:
    """(facts about the file, the pages read, how many of them can be turned into slices)."""
    lines = _run(page.raw, last, deadline).split(b"\n")[:-1]  # the last may be half written
    items = [json.loads(line) for line in lines]
    if items and "error" in items[0]:
        too_big = "This PDF is over the size limit, so only part of it arrived."
        raise EngineError("unsupported", too_big if page.truncated else ERRORS[items[0]["error"]])
    if not items and time.monotonic() < deadline:
        raise EngineError("unsupported", ERRORS["damaged"])  # the reader crashed at once
    file, pages = (items[0], items[1:]) if items else ({"pages": 0}, [])
    pages = [item for item in pages if "done" not in item]
    count = len(pages) if len(pages) == file["pages"] else len(pages) - AHEAD
    if count <= 0:
        raise TimeoutError
    return file, pages, count


# --- cleaning lines ---

PAGE_NUMBER = re.compile(r"\W*(?:page\s*)?(?:\d{1,4}|[ivxl]+)(?:\s*(?:of|/)\s*\d+)?\W*$", re.I)


def _normal_size(pages: list[dict], index: int) -> float:
    """The letter size most text around this page has."""
    sizes: Counter = Counter()
    for page in pages[max(index - BEFORE, 0) : index + 1]:
        for line in page.get("lines", ()):
            sizes[line["size"]] += len(line["text"])
    return sizes.most_common(1)[0][0] if sizes else 0


def _edge_lines(pages: list[dict], index: int) -> dict[int, str]:
    """Lines where a running header or footer can stand: place in the page -> text to compare.

    Page numbers in them are ignored, but "Chapter 4" as a heading differs from "Chapter 3".
    """
    page, normal = pages[index], _normal_size(pages, index)
    lines = sorted(enumerate(page.get("lines", ())), key=lambda item: item[1]["top"])
    ends = {place for place, _ in lines[:3] + lines[-2:]}
    found = {}
    for place, line in lines:
        is_margin = _is_margin(line, page)
        if is_margin or place in ends:
            is_heading = line["size"] >= 1.15 * normal or (line["bold"] and not is_margin)
            text = line["text"]
            found[place] = text if is_heading else re.sub(r"\d+", "#", text)
    return found


def _is_foot(line: dict, page: dict) -> bool:
    return line["top"] > (1 - MARGIN) * page["height"]


def _is_margin(line: dict, page: dict) -> bool:
    return _is_foot(line, page) or line["bottom"] < MARGIN * page["height"]


def _split_repeated(pages: list[dict], index: int) -> tuple[list[dict], list[str]]:
    """(lines of a page, its running header and footer). Their first use is kept."""
    page = pages[index]
    earlier: set[str] = set()
    for i in range(max(index - BEFORE, 0), index):
        earlier.update(_edge_lines(pages, i).values())
    edges = _edge_lines(pages, index)
    kept, dropped = [], []
    for place, line in enumerate(page.get("lines", ())):
        text = line["text"]
        repeated = edges.get(place) in earlier and re.search(r"[^\W\d_]{2}", text)
        is_number = place in edges and PAGE_NUMBER.match(text) and _is_margin(line, page)
        if (repeated or is_number) and not NOTICE.search(text):
            dropped.append(text)
        else:
            kept.append({**line, "foot": _is_foot(line, page)})
    return kept, dropped


# --- lines to paragraphs ---

ENDS = re.compile(r"[.!?:;][\"'”’)\]]*[⁰¹²³⁴⁵⁶⁷⁸⁹]*$")
BULLET = re.compile(r"[•▪●◦■‣–—*-]\s")
LIST_ITEM = re.compile(r"(?:[•▪●◦■‣–—*-]|\(?(?:\d{1,3}|[a-zA-Z]|[ivx]+)[.)])\s")
SOFT_HYPHEN = "\u00ad"  # the reader marks a hyphen at a line end with it


def _join(first: str, second: str, words: set[str]) -> str:
    """Join two lines. A word cut by a hyphen is closed up unless it is written with one."""
    if not first.endswith(SOFT_HYPHEN):
        return f"{first} {second}"
    before = first[:-1].rsplit(None, 1)[-1:] or [""]
    after = re.match(r"\w*", second).group()
    keeps_hyphen = f"{before[0]}-{after}".strip("(“\"'").lower() in words
    return first[:-1] + ("-" if keeps_hyphen or not after else "") + second


def _is_title(line: dict, normal: float) -> bool:
    text = line["text"]
    if line["foot"] or sum(c.isalpha() for c in text) < 3 or len(text) > 200 or "\n" in text:
        return False
    larger = line["size"] >= 1.15 * normal
    return larger or (line["bold"] and len(text) < 100 and not text.endswith((".", ",", ";", ":")))


def _starts_new(line: dict, before: dict, gap: float, right: float) -> bool:
    """True if a line starts a paragraph. `right` is where full lines of its column end."""
    if "\n" in line["text"] or "\n" in before["text"] or BULLET.match(line["text"]):
        return True
    if abs(line["size"] - before["size"]) > 0.12 * before["size"]:
        return True
    ended = bool(ENDS.search(before["text"]))
    if line["column"] != before["column"] or line["top"] < before["top"]:
        return ended
    if line["top"] - before["bottom"] > gap + 0.35 * line["size"]:
        return True
    short = before["x1"] < right - 4 * line["size"]
    indented = line["x0"] > before["x0"] + 0.7 * line["size"]
    return (ended and (short or indented)) or (short and bool(LIST_ITEM.match(line["text"])))


def _usual_gap(lines: list[dict]) -> float:
    gaps = sorted(
        b["top"] - a["bottom"]
        for a, b in zip(lines, lines[1:])
        if a["column"] == b["column"] and -a["size"] < b["top"] - a["bottom"] < 2 * a["size"]
    )
    return gaps[len(gaps) // 2] if gaps else 0


def _paragraphs(lines: list[dict], normal: float, words: set[str]) -> list[dict]:
    """Lines joined to paragraphs and headings: the first line of each, with all its text."""
    gap = _usual_gap(lines)
    rights: dict[int, float] = {}
    for line in lines:
        rights[line["column"]] = max(rights.get(line["column"], 0), line["x1"])
    found: list[dict] = []
    before = None
    for line in lines:
        title = _is_title(line, normal)
        same = found and found[-1]["title"] == title
        same = same and not _starts_new(line, before, gap, rights[line["column"]])
        if same and not (title and line["bold"] != before["bold"]):
            found[-1]["text"] = _join(found[-1]["text"], line["text"], words)
            found[-1]["lines"] += 1
        else:
            found.append({**line, "title": title, "lines": 1})
        before = line
    for item in found:
        item["text"] = item["text"].replace(SOFT_HYPHEN + " ", "").replace(SOFT_HYPHEN, "-")
    return found


# --- slices ---


def _cell(text: str) -> str:
    return re.sub(rf"{SOFT_HYPHEN}\s*", "", text)


def _add_table(builder: SliceBuilder, table: dict) -> None:
    caption = table["caption"]
    if caption.endswith(SOFT_HYPHEN):  # its first line ends inside a word
        caption = caption.rsplit(" ", 1)[0]
    rows = [" | ".join(map(_cell, row)) for row in table["rows"]]
    builder.flush()
    builder.table(caption[:200], rows, " | ".join(map(_cell, table["header"])))


def _add_paragraph(builder: SliceBuilder, item: dict, normal: float) -> None:
    text = item["text"]
    heading = heading_line(text) if item["lines"] == 1 else None
    if item["title"] and text != builder.page_title:
        # Larger letters stand higher. Bold text of normal size comes below all of them.
        level = max(2, 9 - int(10 * (item["size"] / normal - 1))) if normal else 9
        builder.heading(level, text)
    elif item["title"]:
        return  # already the first step of every path
    elif heading:
        builder.heading(10 + heading[0], text)
    else:
        if number := paragraph_number(text):
            builder.heading(10 + PARAGRAPH_LEVEL, number)
        builder.block(Block(text, whole="\n" in text or bool(LIST_ITEM.match(text))))


def _words(lines: list[dict]) -> set[str]:
    return {w.strip("(“\"'.,;:)”").lower() for line in lines for w in line["text"].split()}


def _runs_on(item: dict, following: list[dict]) -> bool:
    """True if a page's last paragraph goes on at the top of the next page."""
    if not following or item["title"] or following[0]["title"] or ENDS.search(item["text"]):
        return False
    rest = following[0]["text"]
    is_text = "\n" not in item["text"] + rest and not LIST_ITEM.match(rest)
    return is_text and rest[:1].islower()


def _add_page(builder: SliceBuilder, page: dict, items: list[dict], normal: float) -> None:
    """Add a page's paragraphs, each table before the first paragraph that stands below it."""
    tables = page.get("tables", [])
    if not tables and all(item["text"] == builder.page_title for item in items):
        items = [{**item, "title": False} for item in items]  # nothing else would show it
    for item in items:
        above = [t for t in tables if t["top"] < item["top"] and t["x0"] < item["x1"]]
        for table in [t for t in above if t["x1"] > item["x0"]]:
            _add_table(builder, table)
            tables = [t for t in tables if t is not table]
        _add_paragraph(builder, item, normal)
    for table in tables:
        _add_table(builder, table)
    builder.flush()
    if page.get("sideways"):
        builder.minor = True
        builder.block(Block(page["sideways"]))
        builder.flush()
        builder.minor = False


def _build(pages: list[dict], title: str, count: int) -> tuple[SliceBuilder, list[str]]:
    """Slices of the first `count` pages, and the text left out of them."""
    builder = SliceBuilder(title)
    cleaned = [_split_repeated(pages, i) for i in range(min(count + 1, len(pages)))]
    paragraphs = []
    for i, (lines, _) in enumerate(cleaned):
        words = _words(lines)
        paragraphs.append(_paragraphs(lines, _normal_size(pages, i), words))
    left_out = []
    for i in range(count):
        items = paragraphs[i]
        following = paragraphs[i + 1] if i + 1 < len(paragraphs) else []
        crossing = items.pop() if items and _runs_on(items[-1], following) else None
        builder.pages = f"page {i + 1}"
        _add_page(builder, pages[i], items, _normal_size(pages, i))
        if crossing:
            builder.pages = f"pages {i + 1}–{i + 2}"
            builder.block(Block(f"{crossing['text']} {following.pop(0)['text']}"))
            builder.flush()
        left_out += [*cleaned[i][1], pages[i].get("hidden", "")]
    builder.close()
    return builder, [text for text in left_out if text]


# --- facts about the file ---

BAD_TITLE = re.compile(r"untitled|microsoft word|\.(?:docx?|pdf|indd|tex|qxd)\b|^\W*$", re.I)


def _title(info: dict, first: dict, url: str) -> str:
    """The title the file gives, else its largest text on page one, else its name."""
    given = " ".join((info.get("Title") or "").split())
    if len(given) > 3 and not BAD_TITLE.search(given):
        return given
    lines = [n for n in first.get("lines", ()) if sum(c.isalpha() for c in n["text"]) > 3]
    largest = max((line["size"] for line in lines), default=0)
    text = " ".join(line["text"] for line in lines if line["size"] == largest)
    if 0 < len(text) <= 200:
        return text
    parts = urlsplit(url)
    return unquote(parts.path.rsplit("/", 1)[-1]) or parts.hostname or ""


def _date(info: dict, first: dict) -> str | None:
    """A date written on page one, else the file's own."""
    if found := visible_date("\n".join(line["text"] for line in first.get("lines", ()))):
        return found
    for key in ("ModDate", "CreationDate"):
        if digits := re.match(r"D:(\d{4})(\d\d)(\d\d)", info.get(key) or ""):
            return parse_date("-".join(digits.groups()))
    return None


def _list(numbers: list[int]) -> str:
    shown = ", ".join(map(str, numbers[:15]))
    return shown + (f" and {len(numbers) - 15} more" if len(numbers) > 15 else "")


def _notes(pages: list[dict], numbers: range) -> list[str]:
    """What could not be read on the given pages."""
    kinds = (
        ("failed_tables", "Tables that could not be read reliably, left as plain text: page {}. "
         "Check which column a number belongs to."),
        ("scanned", "Pages that are only a picture, so their text can't be read: {}."),
        ("unreadable", "Pages that could not be read: {}."),
    )  # fmt: skip
    found = ((text, [n for n in numbers if pages[n - 1].get(key)]) for key, text in kinds)
    return [text.format(_list(bad)) for text, bad in found if bad]


# --- the whole file ---


def read_pdf(page: FetchedPage, deadline: float, slice_id: str = "") -> Document:
    wanted = re.match(r"[st]-p(\d{1,5})-", slice_id)
    only = int(wanted.group(1)) if wanted else 0
    file, pages, count = _read_pages(page, only + AHEAD if only else 0, deadline)
    if all(item.get("scanned") for item in pages) and len(pages) == file["pages"]:
        raise EngineError("unsupported", "This PDF is a scan: pictures of pages without text.")
    title = _title(file["info"], pages[0], page.url)
    builder, left_out = _build(pages, title, count)
    # Page 3's slices may end on page 4, so both count when page 3 is opened.
    numbers = range(only, min(only + 1, count) + 1) if 0 < only <= count else range(1, count + 1)
    notes = _notes(pages, numbers)
    if count < file["pages"] and not only:
        notes.insert(0, f"Only the first {count} of {file['pages']} pages were read in time.")
    return Document(
        url=page.url,
        status=page.status,
        title=title,
        date=_date(file["info"], pages[0]),
        slices=tuple(builder.slices),
        truncated=page.truncated,
        is_pdf=True,
        hidden_text="\n".join(left_out),
        notes=tuple(notes),
        complete=count == file["pages"],
    )
