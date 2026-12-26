"""Turn a fetched page into slices: sections and tables with their exact wording.

    doc = extract(page)

A slice ID depends only on the page (kind, heading path, position among equal paths),
never on the query, so /open can rebuild it after a restart.
Clutter is left out of slices but kept in doc.hidden_text, so safety checks still see it.
Hook: add an entry to EXTRACTORS for a new content type. PDFs are read by pdf.py.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date, datetime
from itertools import zip_longest
from urllib.parse import unquote, urlsplit

from selectolax.lexbor import LexborHTMLParser

from .charts import Chart, describe, draws_chart, read_scripts, read_svg
from .models import Document, EngineError, FetchedPage, Slice

# --- sizes ---

SLICE_CHARS = 1200  # aim for about 300 tokens
TABLE_CHARS = 6000  # a table up to about 1,500 tokens, such as a balance sheet, stays whole
ITEM_CHARS = 4000  # a longer list item or quote may be split between its paragraphs
MAX_CHARS = 40_000  # nothing may be longer, so /open always fits its limit
MAX_HEADING_CHARS = 200
MAX_TEXT = 2_000_000  # characters of plain text; raw data dumps can be far longer
TITLE_CHARS = 60


def count_tokens(text: str) -> int:
    """Estimate: about four UTF-8 bytes per token. Swap in a real tokenizer here."""
    return (len(text.encode("utf-8")) + 3) // 4


# --- what counts as clutter ---

SILENT = {
    "script", "style", "template", "svg", "iframe", "head", "title", "object", "canvas",
    "audio", "video", "datalist", "-comment",
}  # fmt: skip
CONTROLS = {"button", "select", "textarea", "noscript"}
SKIP_LINK = re.compile(r"(?:skip|jump) to\b", re.I)
EDIT_LINK = re.compile(r"\[\s*edit\s*\]", re.I)
COPYRIGHT = re.compile(r"^(?:©|\(c\)|copyright\b)", re.I)
WIKI_HEADER = re.compile(
    r"\d+ languages|(?:add|edit) (?:languages|links)|from \w+, the free encyclopedia"
    r"|this article (?:includes a list of|needs additional citations|relies) .*"
    r"|\(?learn how and when to remove this message\)?", re.I | re.S
)
COOKIE_BOX = re.compile(r"cookie|consent|gdpr", re.I)
COOKIE_TEXT = re.compile(
    r"\buses? (?:\w+ ){0,4}cookies|\bcookie (?:policy|settings|preferences|notice)"
    r"|\b(?:accept|reject|allow) (?:all )?(?:\w+ )?cookies",
    re.I,
)
# These change what a page means, so they stay wherever they are.
NOTICE = re.compile(
    r"\b(?:out ?dated|out of date|obsolete|superseded|replaced|archived?|deprecated|suspended"
    r"|suspension|withdrawn|repealed|revoked|amended|no longer|not current|corrections?|corrected"
    r"|errat(?:um|a)|retract(?:ed|ion)|recall(?:ed|s)?|expired|discontinued|cancell?ed|postponed"
    r"|(?:old|older|newer|latest|current|previous) version|draft)\b"
    r"|\b(?:log|sign)(?:ged|ned)?[ -]?in (?:to|for|and|before)\b"
    r"|\b(?:please|must|need to) (?:be )?(?:log|sign)(?:ged|ned)?[ -]?in\b",
    re.I,
)

# --- reading nodes ---

BLOCK = {  # everything else is inline, as in a browser
    "address", "article", "aside", "blockquote", "body", "caption", "center", "dd", "details",
    "dialog", "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form", "h1",
    "h2", "h3", "h4", "h5", "h6", "header", "hgroup", "hr", "legend", "li", "main", "menu",
    "nav", "ol", "optgroup", "option", "p", "pre", "search", "section", "summary", "table",
    "tbody", "td", "tfoot", "th", "thead", "tr", "ul",
}  # fmt: skip
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.I)
BREAK = "\0"  # stands for <br> until text is collapsed; HTML text can't contain it


def _collapse(raw: str) -> str:
    """Collapse white space the way a browser does; keep <br> as a line break."""
    lines = (" ".join(part.split()) for part in raw.split(BREAK))
    return "\n".join(line for line in lines if line)


def _one_line(raw: str) -> str:
    return " ".join(raw.replace(BREAK, " ").split())


def _is_hidden(node) -> bool:
    attrs = node.attributes
    if "hidden" in attrs and (attrs["hidden"] or "").lower() != "until-found":
        return True
    return bool(HIDDEN_STYLE.search(attrs.get("style") or ""))


def _is_menu(node) -> bool:
    attrs = node.attributes
    if node.tag == "nav" or (attrs.get("role") or "").lower() == "navigation":
        return True
    if node.tag not in BLOCK or not COOKIE_BOX.search(
        f"{attrs.get('id') or ''} {attrs.get('class') or ''}"
    ):
        return False
    if node.css_first("h1, main, article") is not None:
        return False
    text = node.text(separator=" ")
    return len(text) < 3000 and bool(COOKIE_TEXT.search(text))


def _children(node) -> list:
    found = []
    child = node.child
    while child is not None:
        found.append(child)
        child = child.next
    return found


def _raw_text(node, removed: list[str], gap: str = " ", controls: bool = False) -> str:
    """Visible text of a node, with `gap` between its blocks. Other text goes to `removed`."""
    parts: list[str] = []
    stack = _children(node)[::-1]
    while stack:
        item = stack.pop()
        if isinstance(item, str) or item.tag == "br":
            if parts and not parts[-1].endswith(gap):
                parts.append(gap)
        elif item.tag == "-text":
            parts.append(item.text_content or "")
        elif item.tag in SILENT:
            continue
        elif _is_hidden(item) or _is_menu(item) or (item.tag in CONTROLS and not controls):
            removed.append(item.text(separator=" "))
        else:
            children = _children(item)[::-1]
            stack.extend([gap, *children, gap] if item.tag in BLOCK else children)
    return "".join(parts)


# --- splitting text ---

QUOTED = re.compile(r"\"[^\"]{1,1000}\"|“[^”]{1,1000}”|«[^»]{1,1000}»")
OPENING_QUOTES = ("\"", "“", "«")
SENTENCE_END = re.compile(r"(\S{0,12})[.!?][\"'”’)\]]*\s+(?=[^a-z\s])|[。！？]")
ABBREVIATIONS = set(
    "vs no nos cir inc co corp ltd mr mrs ms dr prof sec art fig etc al ch dept app supp".split()
)


@dataclass(frozen=True)
class Block:
    text: str
    whole: bool = False  # never cut inside: list items, quotes, code, table rows
    joined: bool = False  # stays with the block before it
    link_chars: int = 0


def sentence_ends(text: str) -> list[int]:
    ends = []
    for match in SENTENCE_END.finditer(text):
        word = (match.group(1) or "").lower().lstrip("(\"“")
        is_short = 0 < len(word) <= 2 and word.isalpha()
        if not (is_short or "." in word or word in ABBREVIATIONS):
            ends.append(match.end())
    return ends


def _split_text(text: str) -> list[str]:
    """Cut long text at sentence ends. Only text without any is cut at line ends or spaces."""
    pieces = _cut(text, sentence_ends(text)) if len(text) > SLICE_CHARS else [text]
    for gap in (r"\n", r"\s"):
        shorter = []
        for piece in pieces:
            ends = [match.end() for match in re.finditer(gap, piece)]
            shorter.extend(_cut(piece, ends) if len(piece) > ITEM_CHARS else [piece])
        pieces = shorter
    return [part for piece in pieces for part in _chop(piece)]


def _cut(text: str, ends: list[int]) -> list[str]:
    """Cut at the given places into parts of about SLICE_CHARS, never inside a quote."""
    quotes = [match.span() for match in QUOTED.finditer(text)]
    parts, start, last, quote = [], 0, 0, 0
    for end in [*ends, len(text)]:
        while quote < len(quotes) and quotes[quote][1] < end:
            quote += 1
        if quote < len(quotes) and quotes[quote][0] <= end < quotes[quote][1]:
            continue
        if end - start > SLICE_CHARS and last > start:
            parts.append(text[start:last])
            start = last
        last = end
    parts.append(text[start:])
    return [part.rstrip() for part in parts if part.strip()]


def _chop(text: str) -> list[str]:
    """Last resort for text over the hard limit: cut at a line end or a space."""
    parts = []
    while len(text) > MAX_CHARS:
        cut = max(text.rfind("\n", 0, MAX_CHARS), text.rfind(" ", 0, MAX_CHARS)) + 1
        parts.append(text[: cut or MAX_CHARS].rstrip())
        text = text[cut or MAX_CHARS :]
    return [*parts, text]


def _units(blocks: list[Block], joiner: str) -> list[str]:
    """Pieces that must each stay in one slice. A quote stays with what introduces it."""
    units: list[str] = []
    before = ""
    for block in blocks:
        first, *rest = _chop(block.text) if block.whole else _split_text(block.text)
        is_quote = first.startswith(OPENING_QUOTES) and not before.startswith(OPENING_QUOTES)
        joined = block.joined or is_quote or before.endswith(":")
        if units and joined and len(units[-1]) + len(first) < MAX_CHARS:
            units[-1] += joiner + first
        else:
            units.append(first)
        units.extend(rest)
        before = block.text
    return units


def _pack(units: list[str], joiner: str, header: str = "", whole: int = 0) -> list[str]:
    """Join units into parts of about SLICE_CHARS. `header` is repeated in each part.

    Units that fit in `whole` characters together are not split up.
    """
    everything = joiner.join([header, *units] if header else units)
    if units and len(everything) <= whole:
        return [everything]
    parts: list[list[str]] = []
    size = 0
    limit = max(SLICE_CHARS, 2 * len(header))
    for unit in units:
        if not parts or size + len(unit) > limit:
            parts.append([header] if header else [])
            size = len(header)
        parts[-1].append(unit)
        size += len(unit) + len(joiner)
    return [joiner.join(part) for part in parts]


# --- headings written as plain text ---

NAMED_LEVELS = {
    "title": 1, "book": 1, "part": 2, "schedule": 2, "appendix": 2, "chapter": 3, "article": 4,
    "section": 5, "sec.": 5, "§": 5, "§§": 5,
}  # fmt: skip
NAMED = re.compile(
    r"((?i:title|book|part|schedule|appendix|chapter|article|section|sec\.|§§?))"
    r"\s*(?:\d|[IVXLC]+\b)"
)
NUMBERED = re.compile(r"(\d{1,3}(?:\.\d{1,3})*)(?:\.|(?<=\.\d)|(?<=\.\d\d))\s+[\"“]?[^\W\d_]")
NUMBERED_NAME = re.compile(r"[A-Z]\w+ No\. \d+$")  # "Circular No. 7"
ROMAN = re.compile(r"[IVXLC]{1,6}\.\s+\S")
NUMBERED_PARAGRAPH = re.compile(
    r"(§§?\s?\d[\w.()-]*|¶\s?\d+|\[\d{1,3}\]|\(?\d{1,3}(?:\.\d+)*[.)])\s+\S"
)
MARK_LEVEL = 99  # the number of a paragraph stands below every heading


def heading_line(line: str) -> tuple[int, str] | None:
    """(level, text) if a short line reads like "Article 5", "2.1. Scope" or "IV. Costs"."""
    if len(line) > 100 or "\n" in line:
        return None
    if named := NAMED.match(line):
        return NAMED_LEVELS[named.group(1).lower()], line
    if line.endswith((".", ",", ";", ":", "!", "?")):
        return None
    if NUMBERED_NAME.match(line):
        return 3, line
    if ROMAN.match(line):
        return 4, line
    if numbered := NUMBERED.match(line):
        return min(6 + numbered.group(1).count("."), 8), line
    return None


def paragraph_number(text: str) -> str | None:
    """The number of a numbered paragraph, such as "12." in a judgment."""
    found = NUMBERED_PARAGRAPH.match(text.lstrip()) if len(text) >= 150 else None
    return found.group(1) if found else None


PERIOD = re.compile(r"(?:at|as of|for the|(?:fiscal )?years?|\w+ months)\b.*(?:\d|\bended\b)", re.I)


def is_title(text: str) -> bool:
    """True if a line reads like a title: short, starting with a capital, not a sentence."""
    if len(text) > 100 or len(text.split()) > 14 or not re.search(r"[^\W\d_]{3}", text):
        return False
    if text.endswith((".", ",", ";", ":", "!", "?")) or "\n" in text or " | " in text:
        return False
    if PERIOD.match(text) or parse_date(text):
        return False
    return text[0].isupper() or text[0].isdigit()


# --- building slices ---


def _first_words(text: str) -> str:
    line = " ".join(text[: TITLE_CHARS * 4].split())
    return line if len(line) <= TITLE_CHARS else line[:TITLE_CHARS].rsplit(" ", 1)[0] + "…"


class SliceBuilder:
    """Collects headings and blocks in page order and turns them into slices."""

    def __init__(self, page_title: str, joiner: str = "\n"):
        self.slices: list[Slice] = []
        self.headings: list[tuple[int, str]] = []
        self.minor = False  # what follows is probably not the page's main content
        self.pages = ""  # in a PDF: "page 3" or "pages 3–4", shown in titles and paths
        self.page_title = page_title[:MAX_HEADING_CHARS]
        self._joiner = joiner
        self._blocks: list[Block] = []
        self.bare = False  # the last heading has no text of its own yet
        self._loose: list[str] = []  # headings that never got any text
        self._loose_path: tuple[str, ...] = ()
        self._seen: Counter = Counter()

    def heading(self, level: int, text: str) -> None:
        if self.bare and self.headings[-1][0] >= level:
            self._keep_bare_heading()
        else:
            self.flush()
        self.headings = [item for item in self.headings if item[0] < level]
        self.headings.append((level, text[:MAX_HEADING_CHARS]))
        self.bare = True

    def mark(self, number: str) -> None:
        """Name the paragraph that follows after its number, such as "(2)"."""
        self.heading(MARK_LEVEL, number)

    def _end_mark(self) -> None:
        if self.headings and self.headings[-1][0] == MARK_LEVEL:
            self.flush()
            self.headings.pop()

    def block(self, block: Block) -> None:
        if not block.whole and is_title(block.text):
            self._end_mark()
        self._blocks.append(block)
        self.bare = False

    def table(self, caption: str, lines: list[str], header: str, kind: str = "table") -> None:
        self._end_mark()
        self.flush()  # text above the table stays above it
        path = self._path()
        name = caption or (self.headings[-1][1] if self.headings else "")
        rows = [piece for line in lines for piece in _chop(line)]
        parts = _pack(rows, "\n", header, whole=TABLE_CHARS)
        self._add(kind, (*path, caption) if caption else path, name, parts, self.minor)
        self.bare = False

    def flush(self) -> None:
        """End the current section."""
        if self._loose:
            self._add("section", self._loose_path, "", _pack(self._loose, "\n"), self.minor)
            self._loose = []
        if self._blocks:
            length = sum(len(block.text) for block in self._blocks)
            mostly_links = sum(block.link_chars for block in self._blocks) > 0.6 * length
            name = self.headings[-1][1] if self.headings else ""
            parts = _pack(_units(self._blocks, self._joiner), self._joiner)
            self._add("section", self._path(), name, parts, self.minor or mostly_links)
            self._blocks = []

    def close(self) -> None:
        """End the current section and forget its headings."""
        if self.bare:
            self._keep_bare_heading()
        self.flush()
        self.headings = []

    def _path(self) -> tuple[str, ...]:
        path = tuple(text for _, text in self.headings)
        if self.page_title and not any(level == 1 for level, _ in self.headings):
            path = (self.page_title, *path)
        return (*path, self.pages) if self.pages else path

    def _keep_bare_heading(self) -> None:
        """A heading without text would vanish, so keep it as a line under its parent."""
        _, text = self.headings.pop()
        self.bare = False
        if self._loose and self._path() != self._loose_path:
            self.flush()
        self._loose_path = self._path()
        self._loose.append(text)

    def _add(self, kind: str, path: tuple, name: str, parts: list[str], minor: bool) -> None:
        identity = "\0".join((kind, *path))
        self._seen[identity] += 1
        digest = hashlib.sha256(f"{identity}\0{self._seen[identity]}".encode()).hexdigest()[:10]
        if page := re.search(r"\d+", self.pages):
            digest = f"p{page.group()}-{digest}"  # /open reads a PDF only up to this page
        for number, text in enumerate(parts, 1):
            title = name[:MAX_HEADING_CHARS]
            if not name:
                title = _first_words(text)
            elif len(parts) > 1:
                title = f"{_first_words(name)}: {_first_words(text)}"
            title += f" ({self.pages})" if self.pages else ""
            slice_id = f"{kind[0]}-{digest}" + (f"-{number}" if number > 1 else "")
            self.slices.append(Slice(slice_id, kind, title, path, text, minor))


# --- tables ---

MAX_GRID = 500_000  # cells; a larger table keeps its columns as they are

def _span(cell, name: str) -> int:
    try:
        return min(max(int(cell.attributes.get(name) or 1), 1), 50)
    except ValueError:
        return 1


YEAR = re.compile(r"(?:[A-Za-z.,'’ ]|\b\d{1,2}\b)*\b(?:19|20)\d\d\b(?:\s*\([\w ]+\))?")
# What may stand left of the years: "December 31," or "Years ended" or "(In millions)".
BESIDE_YEARS = re.compile(
    r"\(.*\)|.*(?:\bended\b.*|\b\d{1,2},?)|(?:in|\$) .*(?:mil|bil|thous).*", re.I
)
CURRENCY = re.compile(r"\(?(?:[A-Z]{1,3})?[$€£¥₹]\(?")
CLOSING = re.compile(r"\)?\s?%?\)?")


def _join_cells(left: str, right: str) -> str | None:
    """What two neighbouring cells read like as one, or None if they are separate values."""
    if not left or not right or left == right:
        return left or right
    return left + right if CURRENCY.fullmatch(left) or CLOSING.fullmatch(right) else None


def _join_columns(rows: list[list[str]], merged: list[set[int]]) -> list[list[str]]:
    """Undo columns that only serve the layout, such as one for "$" and one for its amount.

    `merged` holds, for each row, the columns whose cell began further left. Neighbours are
    joined if a merged cell or a "$" ties them together and no row has two values there.
    """
    width = max(map(len, rows))
    if width * len(rows) > MAX_GRID:
        return rows
    grid = [row + [""] * (width - len(row)) for row in rows]
    is_title = [len(set(filter(None, row))) < 2 for row in rows]  # says nothing about columns
    kept: list[list[str]] = []
    for i, column in enumerate(map(list, zip(*grid, strict=True))):
        if not any(text and i not in also for text, also in zip(column, merged, strict=True)):
            continue  # empty, or only repeats wider cells
        pairs = list(zip(kept[-1], column, strict=True)) if kept else []
        joined = [_join_cells(left, right) for left, right in pairs]
        tied = any(left and right and left != right for left, right in pairs) or any(
            i in also and not title for also, title in zip(merged, is_title, strict=True)
        )
        if kept and tied and None not in joined:
            kept[-1] = joined
        else:
            kept.append(column)
    joined_rows = map(list, zip(*kept, strict=True))
    return [new if len(old) > 1 else new[:1] for old, new in zip(rows, joined_rows, strict=True)]


def _year_rows(rows: list[list[str]]) -> int:
    """How many rows at the top name the columns by year or date."""
    found = 0
    for number, (first, *rest) in enumerate(rows[:4], 1):
        names = [cell for cell in rest if cell]
        years = [cell for cell in names if YEAR.fullmatch(cell)]
        if first and not BESIDE_YEARS.fullmatch(first) or any(
            re.search(r"\d", cell) and not YEAR.fullmatch(cell) and not BESIDE_YEARS.fullmatch(cell)
            for cell in names
        ):
            break
        found = number if years else found
    return min(found, len(rows) - 1)


def _header(rows: list[list[str]], marked: int) -> list[str]:
    """One name per column. Names above each other are joined: "2025 / Price"."""
    if not marked:  # the page doesn't say, but names without digits over numbers are clear
        first, rest = rows[0], [cell for row in rows[1:] for cell in row[1:]]
        has_names = not any(re.search(r"\d", cell) for cell in first) and all(first[1:])
        with_digits = sum(bool(re.search(r"\d", cell)) for cell in rest)
        marked = int(has_names and 2 * with_digits > len(rest))
    columns = zip_longest(*rows[:marked], fillvalue="")
    return [" / ".join(dict.fromkeys(filter(None, names))) for names in columns]


def _table(node, removed: list[str]) -> tuple[str, list[str], list[list[str]]] | None:
    """(caption, column names, rows), or None for tables used only as layout.

    A merged cell is written in every row and column it covers.
    """
    caption, rows, dropped = "", [], []
    heads: list[bool] = []  # for each row, whether it names the columns
    merged: list[set[int]] = []  # for each row, the columns a merged cell also covers
    groups: list[str] = []  # for each row, the group it belongs to
    group = ""  # the last heading that ran across the whole table
    carried: dict[int, tuple[int, str]] = {}  # column -> (rows left, text) from rowspan
    stack = _children(node)[::-1]
    while stack:
        item = stack.pop()
        if item.tag == "caption":
            caption = _one_line(_raw_text(item, dropped))[:MAX_HEADING_CHARS]
        elif item.tag in ("thead", "tbody", "tfoot"):
            stack.extend(_children(item)[::-1])
        elif item.tag == "tr" and _is_hidden(item):
            dropped.append(item.text(separator=" "))
        elif item.tag == "tr":
            cells = [c for c in _children(item) if c.tag in ("td", "th")]
            dropped.extend(c.text(separator=" ") for c in cells if _is_hidden(c))
            cells = [c for c in cells if not _is_hidden(c)]
            row: list[str] = []
            also: set[int] = set()

            def take_carried():
                while len(row) in carried:
                    left, text = carried.pop(len(row))
                    if left > 1:
                        carried[len(row)] = (left - 1, text)
                    row.append(text)

            for cell in cells:
                if cell.css_first("table, h1, h2, h3") is not None:
                    return None
                take_carried()
                text, down = _one_line(_raw_text(cell, dropped)), _span(cell, "rowspan")
                for place in range(_span(cell, "colspan")):
                    if place and text:
                        also.add(len(row))
                    if down > 1:
                        carried[len(row)] = (down - 1, text)
                    row.append(text)
            take_carried()
            if any(row):
                is_head = item.parent.tag == "thead" or all(c.tag == "th" for c in cells)
                across = len(cells) == 1 and len(row) > 1
                if across and any(len(set(earlier)) > 1 for earlier in rows):
                    is_title = cells[0].tag == "th" or cells[0].css_first("b, strong") is not None
                    group = row[0] if is_title else group
                    row, is_head = row[:1], False
                    groups.append("")
                else:
                    groups.append("" if is_head else group)
                rows.append(row)
                heads.append(is_head)
                merged.append(also)
    if len(rows) < 2 or max(map(len, rows)) < 2:
        return None
    removed.extend(dropped)
    rows = _join_columns(rows, merged)
    for row, group in zip(rows, groups, strict=True):
        row[0] = " / ".join(filter(None, (group, row[0])))
    marked = min((heads + [False]).index(False), len(rows) - 1) or _year_rows(rows)
    header = _header(rows, marked)
    return caption, header, rows[marked or bool(header) :]


# --- HTML pages ---


def _region(node) -> str | None:
    """The part of the page a node starts, if any."""
    role = (node.attributes.get("role") or "").lower()
    if node.tag == "main" or role == "main":
        return "main"
    if node.tag == "footer" or role == "contentinfo":
        return "footer"
    if node.tag == "aside" or role == "complementary":
        return "aside"
    return "menu" if _is_menu(node) else None


ABOVE = 6  # how many paragraphs back the title of a table may stand
COMPANY = re.compile(r".*\b(?:subsidiaries|company|corporation|corp|inc|ltd|plc)\.?", re.I)


def _running_line(text: str) -> str:
    """A line as compared between printed pages, whose footers differ in the page number."""
    return re.sub(r"\d+", "", text) if len(text.split()) > 2 else text


class _HtmlReader:
    """Walks a page once, sending text to the builder and clutter to `removed`."""

    def __init__(self, builder: SliceBuilder, has_main: bool):
        self.builder = builder
        self.removed: list[str] = []
        self.notes: tuple[str, ...] = ()
        self._canvases: list[Chart] = []  # drawn by a script, so only described
        self._raw: list[str] = []  # text of the block being read
        self._link_chars = 0
        self._link_depth = 0
        self._language_link = False
        self._regions: list[str] = ["outside" if has_main else "main"]
        self._saved: list[tuple[list, bool, bool]] = []
        self._above: list[Block] = []  # paragraphs since the last heading or table
        self._titles: Counter = Counter()  # how often each short line was seen
        self._holders: list[list] = []  # open list items, quotes and definitions: [tag, chars]
        builder.minor = has_main

    def read(self, body) -> None:
        # An explicit stack, because pages can nest deeper than Python can recurse.
        stack = [(child, False, None) for child in _children(body)[::-1]]
        while stack:
            node, leaving, region = stack.pop()
            if leaving:
                self._leave(node, region)
            elif self._enter(node):
                region = _region(node)
                self._open(node, region)
                stack.append((node, True, region))
                stack.extend((child, False, None) for child in _children(node)[::-1])
        self._end_block()
        self.builder.close()

    def read_scripts(self, tree) -> None:
        """Add the charts that scripts draw, after the text of the page."""
        self.builder.minor = False
        found: list[Chart] = []
        for node in tree.css("script"):
            charts = read_scripts(node.text())
            found.extend(charts)
            if not charts and draws_chart(node.text()):
                self.notes = ("A script draws a chart whose values can't be read.",)
        for chart in found or self._canvases:
            self.add_chart(chart)

    def _enter(self, node) -> bool:
        """Handle a node. True if its children should be read too."""
        tag = node.tag
        if tag == "-text":
            text = node.text_content or ""
            self._raw.append(text)
            self._link_chars += len(text.strip()) if self._link_depth else 0
        elif tag == "br":
            self._raw.append(BREAK)
        elif tag in ("svg", "img", "canvas"):
            self._picture(node)
        elif tag in SILENT:
            pass
        elif _is_hidden(node):
            self.removed.append(node.text(separator=" "))
        elif tag in CONTROLS:
            self._control(node)
        elif tag == "a" and self._is_skip_link(node):
            self.removed.append(node.text(separator=" "))
        elif tag in HEADINGS and self._regions[-1] != "menu":
            self._heading(node)
        elif tag == "pre":
            self._end_block()
            text = _raw_text(node, self.removed, gap="\n").strip("\n")
            if text.strip():
                self._send(Block(text, whole=True, joined=True))
        else:
            return tag != "table" or not self._table(node)
        return False

    def _open(self, node, region: str | None) -> None:
        if node.tag in BLOCK:
            self._end_block()
        if node.tag == "a":
            self._link_depth += 1
            self._language_link = "hreflang" in node.attributes
        if node.tag in ("li", "blockquote", "dd"):
            self._holders.append([node.tag, 0])
        if region:
            self._end_block()
            self._above.clear()
            self._regions.append("menu" if self._regions[-1] == "menu" else region)
            self._saved.append((self.builder.headings, self.builder.minor, self.builder.bare))
            if region != "menu":
                self.builder.flush()
                self.builder.minor = region != "main"
            if region in ("footer", "aside"):
                self.builder.headings, self.builder.bare = [], False

    def _leave(self, node, region: str | None) -> None:
        if node.tag in BLOCK:
            self._end_block()
        if node.tag == "a":
            self._link_depth -= 1
        if region:
            self._end_block()
            self._above.clear()
            self._regions.pop()
            headings, minor, bare = self._saved.pop()
            if region != "menu":
                self.builder.close()
                self.builder.minor = minor
                if region != "main":  # a heading before a sidebar still gets the text after it
                    self.builder.headings, self.builder.bare = headings, bare
        if node.tag in ("li", "blockquote", "dd"):
            self._holders.pop()

    def _end_block(self) -> None:
        text = _collapse("".join(self._raw))
        if text:
            links = min(self._link_chars, len(text))
            if self._is_clutter(text, links):
                self.removed.append(text)
            else:
                self._paragraph(text, links)
        self._raw.clear()
        self._link_chars = 0

    def _is_clutter(self, text: str, link_chars: int) -> bool:
        if EDIT_LINK.fullmatch(text) or WIKI_HEADER.fullmatch(text):
            return True
        if NOTICE.search(text):
            return False
        only_links = link_chars > 0.8 * len(text)
        if self._regions[-1] == "menu" or (only_links and self._language_link and len(text) < 40):
            return True
        return self._regions[-1] == "footer" and (only_links or bool(COPYRIGHT.match(text)))

    def _paragraph(self, text: str, link_chars: int) -> None:
        if not self._holders:
            if heading := heading_line(text):
                self._above.clear()
                self.builder.heading(10 + heading[0], heading[1])  # below any <h1> to <h6>
                return
            if number := paragraph_number(text):
                self.builder.mark(number)
            self._above.append(Block(text, link_chars=link_chars))
            self.builder.block(self._above[-1])
            return
        tag, chars = self._holders[-1]
        joined = chars < ITEM_CHARS and (tag == "blockquote" or (chars == 0) == (tag == "dd"))
        self._send(Block(text, whole=tag != "dd", joined=joined, link_chars=link_chars))

    def _send(self, block: Block) -> None:
        self.builder.block(block)
        if self._holders:
            self._holders[-1][1] += len(block.text)

    def _control(self, node) -> None:
        text = _one_line(node.text(separator=" "))
        if node.tag == "button" and NOTICE.search(text):
            self._raw.append(f" {text} ")
        else:
            self.removed.append(text)

    def _picture(self, node) -> None:
        """Add a chart as its own slice. The words of other pictures count as left out."""
        attrs = node.attributes
        text = attrs.get("alt") or attrs.get("aria-label") or node.text(separator=" ")
        text = _one_line(text)
        if _is_hidden(node) or self._regions[-1] == "menu":
            self.removed.append(text)
        elif chart := read_svg(node) if node.tag == "svg" else describe(text):
            if node.tag == "canvas":  # a script may still give its values
                self._canvases.append(chart)
            else:
                self._end_block()
                self.add_chart(chart)
        elif text:
            self.removed.append(text)

    def add_chart(self, chart: Chart) -> None:
        self.builder.flush()
        self.builder.table(chart.title[:MAX_HEADING_CHARS], chart.lines, chart.header, "chart")

    def _is_skip_link(self, node) -> bool:
        target = node.attributes.get("href") or ""
        return target.startswith("#") and bool(SKIP_LINK.match(_one_line(node.text())))

    def _heading(self, node) -> None:
        self._end_block()
        # Accordions put the question in a button, so buttons count here.
        text = _one_line(_raw_text(node, self.removed, controls=True)).rstrip("¶# ")
        if text:
            self._above.clear()
            self.builder.heading(int(node.tag[1]), text)

    def _title_above(self) -> str:
        """The nearest short title above a table, past notes on units and a few paragraphs."""
        above, self._above = self._above[-ABOVE:], []
        if len(above) == 1 and self.builder.headings and self.builder.headings[-1][0] == 1:
            return ""  # a single line under the main heading is the page's motto
        titles = [b.text for b in above if is_title(b.text) and 2 * b.link_chars < len(b.text)]
        titles = [text for text in titles if not COMPANY.fullmatch(text)]
        self._titles.update(map(_running_line, titles))
        # A line seen many times is the header or footer of a printed page.
        kept = [text for text in titles if self._titles[_running_line(text)] <= 3]
        return kept[-1] if kept else ""

    def _table(self, node) -> bool:
        if self._regions[-1] == "menu" or (table := _table(node, self.removed)) is None:
            return False
        self._end_block()
        caption, header, rows = table
        lines = [" | ".join(row) for row in rows]
        self.builder.table(caption or self._title_above(), lines, " | ".join(header))
        return True


PRINTED = 20_000  # characters; a page with this much text in <pre>, and little else, is plain text


def _extract_html(page: FetchedPage) -> Document:
    tree = LexborHTMLParser(page.text)
    title_node = tree.css_first("title")
    title = " ".join(title_node.text().split()) if title_node else ""
    title = title or urlsplit(page.url).hostname or ""
    printed = "\n".join(node.text() for node in tree.css("pre"))
    if len(printed) > PRINTED and tree.body and len(printed) > 0.8 * len(tree.body.text()):
        return _extract_text(replace(page, text=printed))  # such as an old standard
    main = tree.css_first("main, [role=main]")
    has_main = main is not None and len(_one_line(main.text(separator=" "))) >= 200
    builder = SliceBuilder(title)
    reader = _HtmlReader(builder, has_main)
    if tree.body:
        reader.read(tree.body)
        reader.read_scripts(tree)
    removed = (_one_line(text) for text in reader.removed)
    return Document(
        url=page.url,
        status=page.status,
        title=title,
        date=_page_date(tree, builder.slices),
        slices=tuple(builder.slices),
        truncated=page.truncated,
        has_password_field=tree.css_first("input[type=password]") is not None,
        hidden_text="\n".join(text for text in removed if text),
        notes=reader.notes,
    )


# --- plain text ---


def _plain_heading(line: str) -> tuple[int, str] | None:
    if marked := re.match(r"(#{1,6})\s+(\S.*)$", line):  # Markdown
        return len(marked.group(1)), marked.group(2)
    if line.isupper() and 4 <= len(line) <= 80 and "\n" not in line:
        return heading_line(line) or (5, line)
    return heading_line(line)


def _text_table(text: str) -> tuple[str, str, list[str], str] | None:
    """(text before, column names, rows, text after) of a table drawn with "|" as in Markdown."""
    lines = text.split("\n")
    rule = next((i for i, line in enumerate(lines) if {"-", "|"} <= set(line) <= set("-|: \t")), 0)
    if not rule or "|" not in lines[rule - 1]:
        return None
    end = next((i for i in range(rule, len(lines)) if "|" not in lines[i]), len(lines))
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines[rule - 1 : end]]
    rows = [" | ".join(row) for row in rows]
    return "\n".join(lines[: rule - 1]), rows[0], rows[2:], "\n".join(lines[end:])


PAGE_BREAK = re.compile(r"\n+[^\n]*\[Page \d+\][ \t]*\n[\f\s]*(?:[^\n]*\b(?:19|20)\d\d[ \t]*\n)?\s*?(?=\n|   )")


def _extract_text(page: FetchedPage) -> Document:
    parts = urlsplit(page.url)
    title = unquote(parts.path.rstrip("/").rsplit("/", 1)[-1]) or parts.hostname or ""
    builder = SliceBuilder(title, joiner="\n\n")
    text = PAGE_BREAK.sub("\n", page.text[:MAX_TEXT].replace("\r\n", "\n"))
    for paragraph in re.split(r"\n\s*?\n", text):
        text = paragraph.strip("\n").rstrip()
        if not text.strip():
            continue
        if heading := _plain_heading(text.strip()):
            builder.heading(*heading)
            continue
        if table := _text_table(text):
            before, header, rows, text = table
            if before.strip():
                builder.block(Block(before))
            builder.table("", rows, header)
            if not text.strip():
                continue
        if number := paragraph_number(text):
            builder.mark(number)
        builder.block(Block(text))
    builder.close()
    return Document(
        page.url,
        page.status,
        title,
        None,
        tuple(builder.slices),
        truncated=page.truncated or len(page.text) > MAX_TEXT,
    )


EXTRACTORS: dict[str, Callable[[FetchedPage], Document]] = {
    "text/html": _extract_html,
    "application/xhtml+xml": _extract_html,
}


def extract(page: FetchedPage) -> Document:
    extractor = EXTRACTORS.get(page.content_type)
    if extractor is None:
        is_text = page.content_type.startswith("text/") or page.content_type.endswith(
            ("json", "xml")
        )
        if not is_text:
            raise EngineError("unsupported", "This content type is not supported yet.")
        extractor = _extract_text
    return extractor(page)


# --- dates ---

_MONTHS = {
    name: number
    for number, names in enumerate(
        "jan january,feb february,mar march,apr april,may,jun june,jul july,aug august,"
        "sep sept september,oct october,nov november,dec december".split(","),
        1,
    )
    for name in names.split()
}
DATE = (
    r"(\d{4}-\d{2}-\d{2}|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\.?,?\s+\d{4}"
    r"|[A-Za-z]{3,9}\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})"
)
_UPDATED = re.compile(
    r"\b(?:last\s+(?:updated|modified|reviewed|revised|edited)|updated|revised|modified)"
    r"(?:\s+on)?\s*:?\s*" + DATE,
    re.I,
)
_PUBLISHED = re.compile(r"\b(?:published|posted)(?:\s+on)?\s*:?\s*" + DATE, re.I)


def parse_date(value: str | None) -> str | None:
    """YYYY-MM-DD, or None. Day/month order is never guessed, so 03/04/2026 is None."""
    if not value:
        return None
    value = value.strip()
    try:
        if iso := re.match(r"\d{4}-\d{2}-\d{2}", value):
            return date.fromisoformat(iso.group()).isoformat()
        if re.match(r"[A-Za-z]{3}, \d", value):  # Fri, 05 Dec 2025 10:00:00 GMT
            value = value[5:]
        words = re.findall(r"[A-Za-z]+|\d+", re.sub(r"(\d)(?:st|nd|rd|th)\b", r"\1", value))
        if len(words) < 3:
            return None
        day, month, year = words[:3] if words[0].isdigit() else (words[1], words[0], words[2])
        return datetime(int(year), _MONTHS[month.lower()], int(day)).date().isoformat()
    except (ValueError, KeyError):
        return None


def visible_date(text: str) -> str | None:
    """A date the text gives as its last change or publication."""
    found = _UPDATED.search(text) or _PUBLISHED.search(text)
    return parse_date(found.group(1)) if found else None


def _page_date(tree: LexborHTMLParser, slices: list[Slice]) -> str | None:
    """Best date for the page: last change first, then publication."""
    metas: dict[str, str] = {}
    for node in tree.css("meta[content]"):
        attrs = node.attributes
        name = (attrs.get("property") or attrs.get("name") or attrs.get("itemprop") or "").lower()
        metas.setdefault(name, attrs.get("content") or "")
    linked = " ".join(n.text() or "" for n in tree.css('script[type="application/ld+json"]'))
    visible = "\n".join(item.text for item in slices)

    def json_ld(key: str) -> str | None:
        found = re.search(rf'"{key}"\s*:\s*"([^"]+)"', linked)
        return found.group(1) if found else None

    def seen(pattern: re.Pattern) -> str | None:
        found = pattern.search(visible)
        return found.group(1) if found else None

    time_node = tree.css_first("time[datetime]")
    candidates = (
        metas.get("article:modified_time"),
        metas.get("og:updated_time"),
        metas.get("last-modified"),
        metas.get("datemodified"),
        json_ld("dateModified"),
        seen(_UPDATED),
        metas.get("article:published_time"),
        metas.get("datepublished"),
        metas.get("date"),
        json_ld("datePublished"),
        seen(_PUBLISHED),
        time_node.attributes.get("datetime") if time_node else None,
    )
    return next(filter(None, map(parse_date, candidates)), None)
