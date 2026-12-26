"""Turn a fetched page into slices: sections and tables with their exact wording.

    doc = extract(page)

A slice ID depends only on the page (kind, heading path, position among equal paths),
never on the query, so /open can rebuild it after a restart.
Hooks: add an entry to EXTRACTORS for a new content type (PDF, chart data).
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Callable
from datetime import date, datetime
from urllib.parse import unquote, urlsplit

from selectolax.lexbor import LexborHTMLParser

from .models import Document, EngineError, FetchedPage, Slice

MAX_SLICE_CHARS = 4000
MAX_HEADING_CHARS = 200

SKIP = {
    "script", "style", "noscript", "template", "svg", "nav", "button", "select", "iframe",
    "head", "title", "object", "canvas", "audio", "video", "textarea", "datalist", "-comment",
}  # fmt: skip
BLOCK = {  # everything else is inline, as in a browser
    "address", "article", "aside", "blockquote", "body", "caption", "center", "dd", "details",
    "dialog", "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form", "h1",
    "h2", "h3", "h4", "h5", "h6", "header", "hgroup", "hr", "legend", "li", "main", "menu",
    "ol", "optgroup", "option", "p", "pre", "search", "section", "summary", "table", "tbody",
    "td", "tfoot", "th", "thead", "tr", "ul",
}  # fmt: skip
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
ASIDES = {"footer", "aside"}  # their text does not belong to the heading above them
HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.I)
BREAK = "\0"  # stands for <br> until text is collapsed; HTML text can't contain it


def count_tokens(text: str) -> int:
    """Estimate: about four UTF-8 bytes per token. Swap in a real tokenizer here."""
    return (len(text.encode("utf-8")) + 3) // 4


def _collapse(raw: str) -> str:
    """Collapse white space the way a browser does; keep <br> as a line break."""
    lines = (" ".join(part.split()) for part in raw.split(BREAK))
    return "\n".join(line for line in lines if line)


def _is_hidden(node) -> bool:
    attrs = node.attributes
    if "hidden" in attrs and (attrs["hidden"] or "").lower() != "until-found":
        return True
    return bool(HIDDEN_STYLE.search(attrs.get("style") or ""))


def _children(node) -> list:
    found = []
    child = node.child
    while child is not None:
        found.append(child)
        child = child.next
    return found


def _skip(node) -> bool:
    return node.tag in SKIP or (node.attributes.get("role") or "").lower() == "navigation"


def _text(node) -> str:
    """Visible text of a node on one line."""
    parts: list[str] = []
    stack = _children(node)[::-1]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            parts.append(item)
        elif item.tag == "-text":
            parts.append(item.text_content or "")
        elif item.tag == "br":
            parts.append(" ")
        elif not _skip(item) and not _is_hidden(item):
            if item.tag in BLOCK:
                parts.append(" ")
                stack.append(" ")
            stack.extend(_children(item)[::-1])
    return " ".join("".join(parts).split())


# --- slices ---------------------------------------------------------------------------


class _Builder:
    def __init__(self, page_title: str):
        self.page_title = page_title[:MAX_HEADING_CHARS]
        self.slices: list[Slice] = []
        self._seen: Counter = Counter()

    def path(self, headings: list[tuple[int, str]]) -> tuple[str, ...]:
        path = tuple(text for _, text in headings)
        if any(level == 1 for level, _ in headings) or not self.page_title:
            return path
        return (self.page_title, *path)

    def add(self, kind: str, path: tuple[str, ...], title: str, parts: list[str]) -> None:
        identity = "\0".join((kind, *path, title))
        self._seen[identity] += 1
        digest = hashlib.sha256(f"{identity}\0{self._seen[identity]}".encode()).hexdigest()[:10]
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40].strip("-")
        base = "-".join(filter(None, (kind, slug, digest)))
        for number, text in enumerate(parts, 1):
            split = len(parts) > 1
            self.slices.append(
                Slice(
                    slice_id=f"{base}-p{number}" if number > 1 else base,
                    kind=kind,
                    title=f"{title} (part {number} of {len(parts)})" if split else title,
                    path=path,
                    text=text,
                )
            )

    def add_section(self, headings: list[tuple[int, str]], blocks: list[str]) -> None:
        if blocks:
            path = self.path(headings)
            self.add("section", path, path[-1] if path else "Page", _pack(blocks, "\n"))


def _split_long(text: str) -> list[str]:
    """Cut a very long block at a sentence end, or else at white space."""
    parts = []
    while len(text) > MAX_SLICE_CHARS:
        window = text[:MAX_SLICE_CHARS]
        ends = [m.end() for m in re.finditer(r"[.!?][\"')\]]*\s", window)]
        cut = ends[-1] if ends and ends[-1] > MAX_SLICE_CHARS // 3 else 0
        cut = cut or max(window.rfind(" "), window.rfind("\n")) + 1 or MAX_SLICE_CHARS
        parts.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    if text:
        parts.append(text)
    return parts


def _pack(blocks: list[str], joiner: str, header: str = "") -> list[str]:
    """Join blocks into parts under the size limit. `header` is repeated in each part."""
    parts: list[str] = []
    current: list[str] = []
    size = 0
    room = max(MAX_SLICE_CHARS - len(header), MAX_SLICE_CHARS // 2)
    for block in (piece for item in blocks for piece in _split_long(item)):
        if current and size + len(block) > room:
            parts.append(joiner.join(current))
            current, size = [], 0
        current.append(block)
        size += len(block) + len(joiner)
    if current:
        parts.append(joiner.join(current))
    return [f"{header}{joiner}{part}" for part in parts] if header else parts


# --- tables ---------------------------------------------------------------------------


def _span(cell, name: str) -> int:
    try:
        return min(max(int(cell.attributes.get(name) or 1), 1), 50)
    except ValueError:
        return 1


def _table(node) -> tuple[str, list[list[str]], bool] | None:
    """(caption, rows, first row is a header), or None for tables used only as layout."""
    caption, rows = "", []
    header_first = False
    carried: dict[int, tuple[int, str]] = {}  # column -> (rows left, text) from rowspan
    stack = _children(node)[::-1]
    while stack:
        item = stack.pop()
        if item.tag == "caption":
            caption = _text(item)[:MAX_HEADING_CHARS]
        elif item.tag in ("thead", "tbody", "tfoot"):
            stack.extend(_children(item)[::-1])
        elif item.tag == "tr" and not _is_hidden(item):
            cells = [c for c in _children(item) if c.tag in ("td", "th") and not _is_hidden(c)]
            row: list[str] = []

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
                text, down = _text(cell), _span(cell, "rowspan")
                for _ in range(_span(cell, "colspan")):
                    if down > 1:
                        carried[len(row)] = (down - 1, text)
                    row.append(text)
            take_carried()
            if any(row):
                if not rows:
                    header_first = all(c.tag == "th" for c in cells)
                rows.append(row)
    if len(rows) < 2 or max(map(len, rows)) < 2:
        return None
    return caption, rows, header_first


# --- pages ----------------------------------------------------------------------------


def _extract_html(page: FetchedPage) -> Document:
    tree = LexborHTMLParser(page.text)
    title_node = tree.css_first("title")
    title = " ".join(title_node.text().split()) if title_node else ""
    title = title or urlsplit(page.url).hostname or ""
    builder = _Builder(title)
    hidden: list[str] = []
    headings: list[tuple[int, str]] = []
    saved: list[list[tuple[int, str]]] = []
    raw: list[str] = []  # inline text of the block being read
    blocks: list[str] = []  # finished blocks of the section being read

    def end_block():
        text = _collapse("".join(raw))
        raw.clear()
        if text:
            blocks.append(text)

    def end_section():
        end_block()
        builder.add_section(headings, blocks)
        blocks.clear()

    # An explicit stack, because pages can nest deeper than Python can recurse.
    stack = [(child, False) for child in _children(tree.body)[::-1]] if tree.body else []
    while stack:
        node, leaving = stack.pop()
        tag = node.tag
        if leaving:
            if tag in ASIDES:
                end_section()
                headings = saved.pop()
            else:
                end_block()
            continue
        if tag == "-text":
            raw.append(node.text_content or "")
            continue
        if _skip(node):
            continue
        if _is_hidden(node):
            hidden.append(node.text(separator=" "))
            continue
        if tag == "br":
            raw.append(BREAK)
        elif tag in HEADINGS:
            text = _text(node).rstrip("¶# ")[:MAX_HEADING_CHARS]  # drop permalink marks
            if text:
                end_section()
                level = int(tag[1])
                headings = [item for item in headings if item[0] < level] + [(level, text)]
        elif tag == "pre":
            end_block()
            text = (node.text() or "").strip("\n")
            if text.strip():
                blocks.append(text)
        elif tag == "table" and (table := _table(node)):
            end_block()
            caption, rows, header_first = table
            lines = [" | ".join(row) for row in rows]
            header = lines.pop(0) if header_first and len(lines[0]) < MAX_SLICE_CHARS // 2 else ""
            path = builder.path(headings)
            name = caption or (path[-1] if path else "Table")
            full = (*path, caption) if caption else path
            builder.add("table", full, name, _pack(lines, "\n", header))
        else:
            if tag in ASIDES:
                end_section()
                saved.append(headings)
                headings = []
            elif tag in BLOCK:
                end_block()
            if tag in BLOCK:
                stack.append((node, True))
            stack.extend((child, False) for child in _children(node)[::-1])
    end_section()

    return Document(
        url=page.url,
        status=page.status,
        title=title,
        date=_page_date(tree, builder.slices),
        slices=tuple(builder.slices),
        truncated=page.truncated,
        has_password_field=tree.css_first("input[type=password]") is not None,
        hidden_text=" ".join(" ".join(hidden).split()),
    )


def _extract_text(page: FetchedPage) -> Document:
    parts = urlsplit(page.url)
    title = unquote(parts.path.rstrip("/").rsplit("/", 1)[-1]) or parts.hostname or ""
    builder = _Builder(title)
    blocks = [b.strip("\n") for b in re.split(r"\n\s*\n", page.text.replace("\r\n", "\n"))]
    path = builder.path([])
    parts_ = _pack([b for b in blocks if b.strip()], "\n\n")
    if parts_:
        builder.add("section", path, title or "Page", parts_)
    return Document(
        page.url, page.status, title, None, tuple(builder.slices), truncated=page.truncated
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


# --- dates ----------------------------------------------------------------------------

_MONTHS = {
    name: number
    for number, names in enumerate(
        "jan january,feb february,mar march,apr april,may,jun june,jul july,aug august,"
        "sep sept september,oct october,nov november,dec december".split(","),
        1,
    )
    for name in names.split()
}
_DATE = (
    r"(\d{4}-\d{2}-\d{2}|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\.?,?\s+\d{4}"
    r"|[A-Za-z]{3,9}\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})"
)
_UPDATED = re.compile(
    r"\b(?:last\s+(?:updated|modified|reviewed|revised|edited)|updated|revised|modified)"
    r"(?:\s+on)?\s*:?\s*" + _DATE,
    re.I,
)
_PUBLISHED = re.compile(r"\b(?:published|posted)(?:\s+on)?\s*:?\s*" + _DATE, re.I)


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
