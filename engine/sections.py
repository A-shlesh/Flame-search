"""Shape a page's slices so that the first one an agent opens can hold the answer.

    doc = tidy(doc)                      # /inspect and /open
    slices = whole_tables(doc.slices)    # /inspect ranks these
    part = focus(item, query, ...)       # /inspect: only the rows or paragraphs that matter
    part = find(doc, slice_id)           # /open

Site headers move to hidden_text, a short page becomes one section, and tiny neighbours are joined.
A joined slice keeps the ID of its first part, so /open can rebuild it after a restart.
A focused slice adds its line numbers to the ID: "t-1f2e3d4c5b~0.7-9" is lines 0, 7, 8 and 9.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import replace

from .extract import DATE, NOTICE, SLICE_CHARS, YEAR, count_tokens, parse_date
from .models import Document, Slice
from .rank import PRICE, figures_score, is_named, line_scores, named_columns, named_rows
from .rerank import Scored, pieces

SHORT_PAGE = 600  # tokens
TINY = 80  # tokens
HEADER_WORDS = 20  # more loose words than this may be content


def tidy(doc: Document) -> Document:
    headers = [item for item in doc.slices if _is_site_header(item, doc)]
    if len(headers) == len(doc.slices):
        headers = []
    slices = [item for item in doc.slices if item not in headers]
    if not doc.is_pdf:  # /open reads a PDF only in part, so it could not repeat the joining
        slices = _join_all(slices)
    if doc.status == 401:  # a sign-in page may say "0 replies", which is not what the page holds
        slices = [replace(item, text="") for item in slices]
    hidden = "\n".join(filter(None, (doc.hidden_text, *(item.text for item in headers))))
    return replace(doc, slices=tuple(slices), hidden_text=hidden)


# --- site headers ---


def _is_site_header(item: Slice, doc: Document) -> bool:
    """True for a few loose words around the main content, such as "Shop" and "Sign in"."""
    before_content = item is doc.slices[0] and item.path in ((), (doc.title,))
    if item.kind != "section" or not (item.minor or before_content) or NOTICE.search(item.text):
        return False
    lines = item.text.splitlines()
    return len(item.text.split()) <= HEADER_WORDS and all(
        len(line.split()) <= 4 and not line.endswith((".", "!", "?", ":"))
        and not any(char.isdigit() for char in line.split()[0])
        for line in lines
    )


# --- joining ---


def _size(item: Slice) -> int:
    """Tokens of a slice with its own heading, which joining writes into the text."""
    return count_tokens("\n".join((*item.path[-1:], item.text)))


def _join_all(slices: list[Slice]) -> list[Slice]:
    main = [item for item in slices if not item.minor]
    if sum(map(_size, main)) < SHORT_PAGE:
        whole = [_join(main)] if main else []
        return whole + [item for item in slices if item.minor]
    groups: list[list[Slice]] = []
    for item in slices:
        if groups and _belong_together(groups[-1], item):
            groups[-1].append(item)
        else:
            groups.append([item])
    return [_join(group) for group in groups]


def _belong_together(group: list[Slice], item: Slice) -> bool:
    """True if a group or its neighbour is tiny and both stand under the same heading."""
    last = group[-1]
    if last.kind != "section" or item.kind != "section" or last.minor or item.minor:
        return False
    size = sum(map(_size, group))
    added = _size(item)
    if min(size, added) >= TINY or 4 * (size + added) > SLICE_CHARS:
        return False
    parent = last.path[:-1]
    return item.path[:-1] == parent or item.path == parent or item.path[:-1] == last.path


def _join(group: list[Slice]) -> Slice:
    """One slice with every part in page order, each under the headings it had."""
    first = group[0]
    if len(group) == 1:
        return first
    path = first.path
    while any(item.path[: len(path)] != path for item in group):
        path = path[:-1]
    lines: list[str] = []
    shown = path
    for item in group:
        same = 0
        while same < min(len(shown), len(item.path)) and shown[same] == item.path[same]:
            same += 1
        if len(path) < same == len(item.path) < len(shown):
            same -= 1  # back from a deeper heading, so name this one again
        lines.extend(item.path[same:])
        lines.append(item.text)
        shown = item.path
    names = list(dict.fromkeys(item.path[-1] if item.path else item.title for item in group))
    title = ", ".join(names[:3]) + ("…" if len(names) > 3 else "")
    if path and (path[-1] in names or len(names) > 3):
        title = path[-1]
    kind = first.kind if len({item.kind for item in group}) == 1 else "section"
    return replace(first, kind=kind, title=title[:200], path=path, text="\n".join(lines))


# --- tables that were split ---

PART = re.compile(r"([tc]-(?:p\d+-)?[0-9a-f]{10})(?:-\d+)?")


def _base(item: Slice) -> str:
    """The ID all parts of one table share."""
    found = PART.fullmatch(item.slice_id)
    return found.group(1) if found and item.kind != "section" else item.slice_id


def whole_tables(slices: Sequence[Slice]) -> list[Slice]:
    """The slices with the parts of each split table put together again."""
    whole: dict[str, Slice] = {}
    for item in slices:
        key = _base(item)
        if first := whole.get(key):
            header = first.text.split("\n", 1)[0]
            rows = item.text.removeprefix(header + "\n")
            whole[key] = replace(first, title=first.path[-1] if first.path else first.title,
                                 text=f"{first.text}\n{rows}")
        else:
            whole[key] = item
    return list(whole.values())


# --- only the lines that matter ---

SMALL_TABLE, FEW_LINES = 400, 6  # characters and lines; a table up to one of these stays whole
SMALL_SECTION = 700
LONG_PAGE = 2000  # tokens; sections of a shorter page stay whole
FIGURES_TABLE = 1600  # characters; the table of prices or limits stays whole up to this size
MOST_ROWS = 10
FEW_ROWS = 5  # shown when no row is named in the question


def focus(item: Slice, query: str, page_tokens: int, part: str = "") -> Slice:
    """The lines of a slice that answer the question, or the slice itself if it is short.

    `part` is the text in it that fits the question best.
    """
    lines = item.text.split("\n")
    if item.kind == "table" and len(item.text) > SMALL_TABLE and len(lines) > FEW_LINES:
        chosen = _rows(lines, query)
    elif len(item.path) > 1 and is_named(_heading(item), query):
        return item  # the question names this section
    elif item.kind == "section" and len(item.text) > SMALL_SECTION and page_tokens > LONG_PAGE:
        chosen = _paragraphs(lines, query, part)
    else:
        return item
    return item if len(chosen) == len(lines) else _part(item, lines, chosen)


def find(doc: Document, slice_id: str) -> Slice | None:
    """The slice /inspect listed under this ID. `doc` is the page before tidy()."""
    if "+" in slice_id:
        items = [find(doc, part) for part in slice_id.split("+", 1)]
        return _together(items) if all(items) else None
    base, cut, places = slice_id.partition("~")
    # The joined sections come first, then the finer ones that page watch reports.
    slices = (*tidy(doc).slices, *doc.slices)
    if not cut:
        return next((item for item in slices if item.slice_id == base), None)
    item = next((item for item in whole_tables(slices[: len(slices) - len(doc.slices)])
                 if item.slice_id == base), None)
    lines = item.text.split("\n") if item else []
    chosen = _read_places(places, len(lines))
    return _part(item, lines, chosen) if item and chosen else None


def _part(item: Slice, lines: list[str], chosen: Iterable[int]) -> Slice:
    chosen = sorted(chosen)
    text = "\n".join(lines[number] for number in chosen)
    return replace(item, slice_id=f"{item.slice_id}~{_write_places(chosen)}", text=text)


def _write_places(numbers: list[int]) -> str:
    ranges: list[list[int]] = []
    for number in numbers:
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return ".".join(f"{a}-{b}" if a < b else f"{a}" for a, b in ranges)


def _read_places(places: str, count: int) -> list[int]:
    """The line numbers in an ID, or none if they don't fit a text of `count` lines."""
    found: set[int] = set()
    for part in places.split("."):
        if not (match := re.fullmatch(r"(\d{1,7})(?:-(\d{1,7}))?", part)):
            return []
        first, last = int(match.group(1)), int(match.group(2) or match.group(1))
        if last >= count:
            return []
        found.update(range(first, last + 1))
    return sorted(found)


def _cells(line: str) -> list[str]:
    return line.split(" | ")


def _rows(lines: list[str], query: str) -> set[int]:
    """The column names, the rows the question names, and the group each row stands in."""
    top = {0}
    for number, line in enumerate(lines[1:4], 1):  # years may stand below the first line
        cells = [cell for cell in _cells(line)[1:] if cell.strip()]
        if not cells or not all(YEAR.fullmatch(cell) or not re.search(r"\d", cell) for cell in cells):
            break
        if any(YEAR.fullmatch(cell) for cell in cells):
            top.update(range(number + 1))
    named = [n for n in named_rows(lines, query) if n not in top]
    if len(named) == 1 and named[0] < 3 and not re.search(r"\d", lines[named[0]]):
        top.add(named.pop())  # more column names, such as "Assets | Liabilities"
    named = named[:MOST_ROWS]
    if not named and len(lines) <= MOST_ROWS + 5 and named_columns(lines[0], query):
        return set(range(len(lines)))  # a whole column was asked for
    if not named:
        scores = line_scores(lines, query)
        best = max(scores[1:], default=0)
        order = sorted(range(1, len(lines)), key=lambda n: -scores[n])
        named = [n for n in order if n not in top and scores[n] >= 0.6 * best][:FEW_ROWS]
    chosen = top | set(named)
    for number in named:
        above = number - 1
        while above > 0 and any(cell.strip() for cell in _cells(lines[above])[1:]):
            above -= 1
        if above > 0:
            chosen.add(above)
    return chosen


def _paragraphs(lines: list[str], query: str, part: str) -> set[int]:
    """The lines of the best part with their neighbours, up to SMALL_SECTION characters."""
    scores = line_scores(lines, query)
    wanted = [n for n, line in enumerate(lines) if any(p in part.split("\n") for p in pieces(line))]
    wanted = wanted or [max(range(len(lines)), key=lambda n: (scores[n], -n))]
    first = last = max(wanted, key=lambda n: (scores[n], -n))
    size = len(lines[first])
    while first > 0 or last + 1 < len(lines):
        down = last + 1 < len(lines) and (first == 0 or scores[last + 1] >= scores[first - 1])
        following = last + 1 if down else first - 1
        size += len(lines[following])
        if size > SMALL_SECTION:
            break
        first, last = min(first, following), max(last, following)
    if first > 0 and lines[first - 1].endswith(":"):
        first -= 1  # what introduces the first line
    return set(range(first, last + 1))


# --- releases ---

NEWEST = re.compile(r"\b(?:newest|latest|most recent)\b.*\b(?:releases?|versions?|series)\b", re.I)
FIRST = re.compile(r"\b(?:initial|first|original|series)\b", re.I)
VERSION = re.compile(r"(?<![\d.-])(\d{1,3})\.(\d{1,3})(?:\.(\d{1,3}))?(?![\d.]|\w)")
TRIAL = re.compile(r"\d[-. ]?(?:preview|rc|alpha|beta|dev|pre|[ab])[-. ]?\d*\b|release candidate", re.I)
ENDING = re.compile(r"\b(?:end|ends|ended|eol|until|expires?)\b", re.I)
DATED_LINE = 200  # characters; a longer line is prose that may name any version


def releases(slices: Sequence[Slice], query: str) -> list[tuple[Slice, int | None]]:
    """For "newest release" questions: the newest two, as slice and line (None: in its heading).

    Trial versions and those after an "as of" date don't count, nor patches if the question is
    about the first release of a series.
    """
    if not NEWEST.search(query):
        return []
    asked = re.search(rf"\bas of {DATE}", query, re.I)
    limit = parse_date(asked.group(1)) if asked else None
    major = re.search(r"\b(\d+)\.x\b", query)
    found: dict[tuple[int, ...], tuple[Slice, int | None]] = {}
    supported = set()  # versions marked as long-term support
    for item in slices:
        heading = item.path[-1] if item.path else ""
        lines = item.text.split("\n")
        columns = _cells(lines[0]) if item.kind == "table" else []
        for number, line in [(None, heading), *enumerate(lines)]:
            if len(line) > DATED_LINE or TRIAL.search(line):
                continue
            version = VERSION.search(re.sub(DATE, " ", line))
            if not version and re.search(r"\b(?:first )?release", line, re.I) and not TRIAL.search(heading):
                version = VERSION.search(re.sub(DATE, " ", heading))
            day = _release_day(line, columns)
            if not version or not day or limit and day > limit:
                continue
            parts = tuple(int(part or 0) for part in version.groups())
            if major and parts[0] != int(major.group(1)) or FIRST.search(query) and parts[2]:
                continue
            found.setdefault(parts, (item, number))
            if re.search(r"\bLTS\b", f"{heading} {line}"):
                supported.add(parts)
    if supported and re.search(r"\bLTS\b", query):
        found = {parts: place for parts, place in found.items() if parts in supported}
    newest = [found[parts] for parts in sorted(found, reverse=True)[:2]]
    return newest[::-1] if re.search(r"\bprevious\b|\bbefore\b", query, re.I) else newest


def _release_day(line: str, columns: list[str]) -> str | None:
    """The first date in a line that is not the end of something."""
    cells = _cells(line) if columns else [line]
    for place, cell in enumerate(cells):
        about = columns[place] if place < len(columns) else ""
        for day in re.finditer(DATE, cell):
            if not ENDING.search(f"{about} {cell[: day.start()]}"):
                return parse_date(day.group(1))
    return None


def _release_slices(slices: Sequence[Slice], query: str) -> list[Slice]:
    """Slices with only the newest two releases, in one slice if they stand in one."""
    found = releases(slices, query)
    if len(found) == 2 and found[0][0] is found[1][0]:
        places = [[line for _, line in found]]
        items = [found[0][0]]
    else:
        items, places = [item for item, _ in found], [[line] for _, line in found]
    cut = []
    for item, numbers in zip(items, places):
        lines = item.text.split("\n")
        chosen = {0} if item.kind == "table" else set()
        for number in numbers:
            first = number or 0
            after = 0 if item.kind == "table" else 2  # what the release says of itself
            chosen.update(range(first, min(first + after + 1, len(lines))))
        cut.append(item if len(chosen) == len(lines) else _part(item, lines, chosen))
    return cut


# --- definitions ---

NAME = re.compile(r"\b\w+_\w+\b")  # a setting or parameter, such as MAX_FRAME_SIZE
TERM = re.compile(r"[\w.-]+\s*(?:\([^)]*\))?\s*:?\s*¶?")  # a line with only a name, before its text
LONGEST = 1500  # characters


def _definition(slices: Sequence[Slice], query: str) -> list[Slice]:
    """All that is said under the name of a setting, also if it runs on into the next slice."""
    names = {name.lower() for name in NAME.findall(query)}
    for item in slices if names else ():
        lines = item.text.split("\n")
        start = next((n for n, line in enumerate(lines[:-1]) if _term(line) in names), None)
        if start is None:
            continue
        end = _next_term(lines, start + 1)
        found = [_part(item, lines, range(start, end))]
        if end == len(lines) and (following := _following(item, slices)):
            more = following.text.split("\n")
            if rest := _next_term(more, 0):
                found.append(_part(following, more, range(rest)))
        if sum(len(part.text) for part in found) <= LONGEST:
            return [_together(found)]
    return []


def _term(line: str) -> str:
    """The name a line consists of, or ""."""
    name = NAME.search(line) if TERM.fullmatch(line) else None
    return name.group().lower() if name else ""


def _next_term(lines: list[str], start: int) -> int:
    return next((n for n in range(start, len(lines)) if _term(lines[n])), len(lines))


def _following(item: Slice, slices: Sequence[Slice]) -> Slice | None:
    """The next part of a section that was split: "s-1f2e3d4c5b-2" after "s-1f2e3d4c5b"."""
    kind, digest, *number = item.slice_id.split("-")
    if number and not number[0].isdigit():
        return None
    wanted = f"{kind}-{digest}-{int(number[0]) + 1 if number else 2}"
    return next((other for other in slices if other.slice_id == wanted), None)


# --- the outline ---

FEW, SOME = 4, 6  # slices listed for a long page, and for a short one
CLOSE = 0.6  # a slice of a long page is listed if it scores this much of the best
NEARBY = 12  # how many slices are searched for a text that belongs to a price table
BASE_PRICE = re.compile(
    r"\b(?:minimum|base|flat|starts? at|per (?:month|user|seat|year)|monthly)\b.{0,60}[$€£¥]\s?\d"
    r"|[$€£¥]\s?\d.{0,40}\b(?:per|a|/) ?(?:month|user|seat|year)\b", re.I)
TITLE_CHARS = 60


def outline(ranked: Sequence[Scored], query: str, page_title: str = "") -> list[Slice]:
    """The few best slices, each only with its lines that matter."""
    slices = [found.item for found in ranked]
    tokens = sum(count_tokens(item.text) for item in slices)
    if tokens <= LONG_PAGE:
        listed = ranked[:SOME]
    else:
        listed = [found for found in ranked[:FEW] if found.score >= CLOSE * ranked[0].score]
    first = _release_slices(slices, query) or _definition(slices, query)
    taken = {part.partition("~")[0] for item in first for part in item.slice_id.split("+")}
    for found in listed:
        if found.item.slice_id in taken:
            continue
        if len(found.item.text) <= FIGURES_TABLE and figures_score(found.item, query, page_title):
            first.append(found.item)
        else:
            first.append(focus(found.item, query, tokens, found.part))
    if first and PRICE.search(first[0].text) and figures_score(first[0], query, page_title):
        first[0] = _with_base_price(first[0], ranked, query, tokens)
    return first


def _with_base_price(table: Slice, ranked: Sequence[Scored], query: str, tokens: int) -> Slice:
    """A price table together with the short text that names the price of the plan itself."""
    if re.match(r"t-p\d", table.slice_id):
        return table  # /open reads a PDF only up to the page of the first ID
    for found in ranked[:NEARBY]:
        if found.item.kind == "section" and BASE_PRICE.search(found.part):
            text = focus(found.item, query, max(tokens, LONG_PAGE + 1), found.part)
            if BASE_PRICE.search(text.text) and len(text.text) <= SMALL_SECTION:
                return _together([text, table])
    return table


def _together(items: list[Slice]) -> Slice:
    """Two slices opened as one. The ID names both."""
    last = items[-1]
    text = "\n".join(item.text for item in items)
    return replace(last, slice_id="+".join(item.slice_id for item in items), text=text)


PAGES = re.compile(r"pages? \d.*")  # the last step of a path in a PDF
MARK = re.compile(r"\W*\w{1,5}\W*")  # "(2)" says little without its section


def _heading(item: Slice) -> str:
    """The slice's own heading, with the one above it if it says little alone."""
    steps = [step for step in item.path if step.strip()]
    pages = f" ({steps.pop()})" if steps and PAGES.fullmatch(steps[-1]) else ""
    return " > ".join(steps[-2 if steps and MARK.fullmatch(steps[-1]) else -1 :]) + pages


def short_title(item: Slice, listed: Sequence[Slice]) -> str:
    """The slice's own heading, or its first words if another listed slice has the same one."""
    heading = _heading(item)
    if not heading or sum(_heading(other) == heading for other in listed) > 1:
        pages = item.path and PAGES.fullmatch(item.path[-1])
        heading = _shorten(item.text.lstrip(" |")) + (f" ({item.path[-1]})" if pages else "")
    return heading if len(heading) <= TITLE_CHARS + 20 else _shorten(heading)


def _shorten(text: str) -> str:
    text = " ".join(text[: 4 * TITLE_CHARS].split())
    return text if len(text) <= TITLE_CHARS else text[: TITLE_CHARS - 1].rsplit(" ", 1)[0] + "…"


def content(item: Slice) -> str:
    """What /open returns: the slice's own heading, a blank line, then the source text."""
    heading = _heading(item)
    return "\n\n".join(filter(None, (heading, item.text)))
