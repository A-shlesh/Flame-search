"""Shape a page's slices so that the first one an agent opens can hold the answer.

    doc = tidy(doc)                      # /inspect and /open
    slices = whole_tables(doc.slices)    # /inspect ranks these
    part = focus(item, query, ...)       # /inspect: only the rows or paragraphs that matter
    part = find(doc, slice_id)           # /open

Site headers move to hidden_text, a short page becomes one section, and tiny neighbours are joined.
A joined slice keeps the ID of its first part, so /open can rebuild it after a restart.
A focused slice adds its line numbers to the ID: "t-1f2e3d4c5b~0.7-9" is lines 0, 7, 8 and 9,
"s-1f2e3d4c5b~4:0-1" the first two sentences of line 4, and "+" stands between slices opened as one.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace

from .extract import NOTICE, SLICE_CHARS, YEAR, count_tokens, sentence_ends
from .models import Document, Slice
from .match import (
    is_named,
    line_scores,
    named_columns,
    named_rows,
    placed_rows,
    tokenize,
)
from .rerank import Scored, is_sidebar, pieces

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
        if groups and _belongtogether(groups[-1], item):
            groups[-1].append(item)
        else:
            groups.append([item])
    return [_join(group) for group in groups]


def _belongtogether(group: list[Slice], item: Slice) -> bool:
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

MOST_PARTS = 8  # slices opened as one
SMALL_TABLE, FEW_LINES = 400, 6  # characters and lines; a table up to one of these stays whole
SMALL_SECTION = 700
LONG_PAGE = 2000  # tokens; sections of a shorter page stay whole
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
        ids = slice_id.split("+")
        items = [find(doc, part) for part in ids[:MOST_PARTS]]
        return together(items) if all(items) and len(items) == len(ids) else None
    base, cut, places = slice_id.partition("~")
    # The joined sections come first, then the finer ones that page watch reports.
    slices = (*tidy(doc).slices, *doc.slices)
    if not cut:
        return next((item for item in slices if item.slice_id == base), None)
    item = next((item for item in whole_tables(slices[: len(slices) - len(doc.slices)])
                 if item.slice_id == base), None)
    lines = item.text.split("\n") if item else []
    if sentences := re.fullmatch(r"(\d{1,7}):(\d{1,5})-(\d{1,5})", places):
        line, first, last = map(int, sentences.groups())
        fits = line < len(lines) and first <= last < len(_sentences(lines[line]))
        return _part_of_line(item, line, first, last) if fits else None
    chosen = _read_places(places, len(lines))
    return _part(item, lines, chosen) if item and chosen else None


def _part(item: Slice, lines: list[str], chosen: Iterable[int]) -> Slice:
    chosen = sorted(chosen)
    text = "\n".join(lines[number] for number in chosen)
    return replace(item, slice_id=f"{item.slice_id}~{_write_places(chosen)}", text=text)


def _sentences(line: str) -> list[str]:
    ends = [0, *sentence_ends(line), len(line)]
    return [line[a:b].strip() for a, b in zip(ends, ends[1:]) if line[a:b].strip()]


def _part_of_line(item: Slice, line: int, first: int, last: int) -> Slice:
    """Some sentences of one long paragraph, such as "s-1f2e3d4c5b~4:0-1"."""
    text = " ".join(_sentences(item.text.split("\n")[line])[first : last + 1])
    return replace(item, slice_id=f"{item.slice_id}~{line}:{first}-{last}", text=text)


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


def _with_group(lines: list[str], chosen: set[int]) -> set[int]:
    """The chosen rows, and what stands under one that is only a heading, such as "Operating income |  | "."""
    empty = lambda n: not any(_cells(lines[n])[1:])
    found = set(chosen)
    for n in chosen:
        if n and empty(n) and len(_cells(lines[n])) > 1:
            below = next((m for m in range(n + 1, len(lines)) if empty(m)), len(lines))
            found |= set(range(n + 1, min(below, n + 1 + MOST_ROWS)))
    return found


def _grouped_rows(lines: list[str], query: str) -> list[int]:
    """The rows of the groups a question names, such as "Fernland / Number of seats | 4 | 3"."""
    groups: dict[str, list[int]] = {}
    for number, line in enumerate(lines[1:], 1):
        if match := re.match(r"([A-Z][^|/]{2,40}) / ", line):
            groups.setdefault(match[1], []).append(number)
    found = []
    for name in sorted(groups, key=len, reverse=True):  # "West Fernland" is not also "Fernland"
        query, times = re.subn(rf"\b{re.escape(name)}\b", "|", query)
        found += groups[name] if times else []
    return sorted(found)


def _rows(lines: list[str], query: str) -> set[int]:
    """The column names, the rows the question names, and the group each row stands in."""
    top = {0}
    for number, line in enumerate(lines[1:4], 1):  # years may stand below the first line
        cells = [cell for cell in _cells(line)[1:] if cell.strip()]
        if not cells or not all(YEAR.fullmatch(cell) or not re.search(r"\d", cell) for cell in cells):
            break
        if any(YEAR.fullmatch(cell) for cell in cells) and len(set(_cells(line))) > 1:
            top.update(range(number + 1))
    if placed := placed_rows(lines, query):
        return top | placed
    if (grouped := _grouped_rows(lines, query)) and len(grouped) <= MOST_ROWS:
        return top | set(grouped)
    named = [n for n in named_rows(lines, query) if n not in top]
    if len(named) == 1 and named[0] < 3 and not re.search(r"\d", lines[named[0]]):
        top.add(named.pop())  # more column names, such as "Assets | Liabilities"
    named = [n for n in named if lines[n] != lines[0]][:MOST_ROWS]  # long tables repeat their column names
    if not named and len(lines) <= MOST_ROWS + 5 and named_columns(lines[0], query):
        return set(range(len(lines)))  # a whole column was asked for
    if not named:
        scores = line_scores(lines, query)
        best = max(scores[1:], default=0)
        order = sorted(range(1, len(lines)), key=lambda n: -scores[n])
        named = [n for n in order if n not in top and scores[n] >= 0.6 * best and lines[n] != lines[0]][:FEW_ROWS]
    if named and not any(cell.strip() for n in named for cell in _cells(lines[n])[1:]):
        return _with_group(lines, top | set(named))  # only headings were named
    chosen = top | set(named)
    for number in named:
        above = number - 1
        while above > 0 and any(cell.strip() for cell in _cells(lines[above])[1:]):
            above -= 1
        if above > 0:
            chosen.add(above)
    return chosen


ONLY_DATE = re.compile(r"(?:[A-Z][a-z]{2,8}\.? \d{1,2},? \d{4}|\d{1,2} [A-Z][a-z]{2,8} \d{4}|\d{4}-\d\d-\d\d):?")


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
    elif first > 0 and ONLY_DATE.fullmatch(lines[first - 1].strip()):
        first -= 1  # the day it happened
    return set(range(first, last + 1))


LONGEST = 1500  # characters


def _following(item: Slice, slices: Sequence[Slice]) -> Slice | None:
    """The next part of a section that was split: "s-1f2e3d4c5b-2" after "s-1f2e3d4c5b"."""
    kind, digest, *number = item.slice_id.split("-")
    if number and not number[0].isdigit():
        return None
    wanted = f"{kind}-{digest}-{int(number[0]) + 1 if number else 2}"
    return next((other for other in slices if other.slice_id == wanted), None)


LONG_LINE = 1000  # characters


# --- a section the question names ---


def _named_section(ranked: Sequence[Scored], slices: Sequence[Slice], query: str) -> list[Slice]:
    """All parts of the best section, if the question names it and it was split."""
    best = ranked[0].item if ranked else None
    if not best or best.kind != "section" or len(best.path) < 2 or not is_named(_heading(best), query):
        return []
    start = next((item for item in slices if item.path == best.path and item.kind == "section"), best)
    parts = [start]
    while following := _following(parts[-1], slices):
        parts.append(following)
    fits = best in parts and sum(len(part.text) for part in parts) <= LONGEST + 300
    return [together(parts)] if 1 < len(parts) <= MOST_PARTS and fits else []


# --- the outline ---

FEW, SOME = 4, 6  # slices listed for a long page, and for a short one, whose real text must all stay in reach
CLOSE = 0.6  # a slice of a long page is listed if it scores this much of the best
ALMOST, SHORT_PAIR = 0.7, 1200  # part of the best score, and characters of two slices together
BLANK = "(blank)"
TITLE_CHARS = 60


def outline(
    ranked: Sequence[Scored], query: str, page_title: str = "", in_order: Sequence[Slice] = ()
) -> list[Slice]:
    """The few best slices, each only with its lines that matter. `in_order` is the page itself."""
    slices = in_order or [found.item for found in ranked]
    tokens = sum(count_tokens(item.text) for item in slices)
    if tokens <= LONG_PAGE:
        listed = ranked[:SOME]
    else:
        listed = [found for found in ranked[:FEW] if found.score >= CLOSE * ranked[0].score]
    first = _named_section(ranked, slices, query)
    named = bool(first)
    taken = {part.partition("~")[0] for item in first for part in item.slice_id.split("+")}
    first += [focus(f.item, query, tokens, f.part) for f in listed if f.item.slice_id not in taken]
    if first and not named and first[0].kind == "section":
        first[0] = _with_next_best(first[0], ranked, query, tokens)
    return first


def _with_next_best(first: Slice, ranked: Sequence[Scored], query: str, tokens: int) -> Slice:
    """The first slice with another good one that says more of what was asked, if both are short."""
    if tokens <= LONG_PAGE:
        return first
    base = first.slice_id.partition("~")[0]
    others = [
        focus(found.item, query, tokens, found.part)
        for found in ranked[:4]
        if found.item.kind == "section" and found.item.slice_id != base
        and found.score >= ALMOST * ranked[0].score
    ]
    others = [item for item in others if len(first.text) + len(item.text) <= SHORT_PAIR]
    said, *shared = line_scores([first.text, *(first.text + item.text for item in others)], query)
    best = max(range(len(others)), key=lambda n: shared[n], default=None)
    return together([first, others[best]]) if others and shared[best] > said else first


TOLD_WORDS = 0.75  # part of a line's words that the search engine's passage must hold
TOLD_MOST = 700  # characters added


COPY_MOST = 1000  # characters shown of a passage that only the web search has


def best_lines(told: str, query: str) -> str:
    """The lines of a passage that answer best, each with the ones around it."""
    lines = [line for text in re.split(r"\n|\[\.\.\.\]", told) for line in ([text.strip()] if "|" in text else _sentences(text.strip())) if line]
    if sum(map(len, lines)) <= COPY_MOST:
        return "\n".join(lines)
    scores, chosen, size = line_scores(lines, query), set(), 0
    for best in sorted(range(len(lines)), key=lambda n: -scores[n]):
        for n in (best, best - 1, best + 1):
            if 0 <= n < len(lines) and n not in chosen and size + len(lines[n]) <= COPY_MOST:
                chosen.add(n)
                size += len(lines[n])
    return "\n".join(lines[n] for n in sorted(chosen))


def _said(sentence: str, shown: str) -> bool:
    """True if this sentence, or one with the same words and figures, is shown already."""
    words = set(tokenize(sentence))
    return sentence in shown or any(len(words & set(tokenize(other))) >= 0.9 * len(words) for line in shown.split("\n") for other in _sentences(line))


def holds(passage: str, preview: str) -> bool:
    """True if a passage already says nearly all that a preview does."""
    words = set(tokenize(preview))
    return len(words & set(tokenize(passage))) >= 0.9 * len(words)


def with_told(
    listed: list[Slice], slices: Sequence[Slice], told: str, query: str, copy: Callable[[str], Slice | None] | None = None
) -> list[Slice]:
    """The first slice with the passage of the page for which the web search chose it, if it is missing."""
    if not listed or not told:
        return listed
    is_pdf = bool(re.match(r"[st]-p\d", listed[0].slice_id))  # /open reads it only up to the page of the first ID
    if is_pdf:
        slices = ()
    chunks = [set(tokenize(chunk)) for chunk in re.split(r"\[\.\.\.\]", told)]
    shown = listed[0].text
    places: list[tuple[Slice, int, int, str]] = []
    for item in slices:
        if is_sidebar(item):
            continue
        for line, text in enumerate(item.text.split("\n")):
            for number, sentence in enumerate(_sentences(text) if item.kind == "section" else [text]):
                words = set(tokenize(sentence))
                if len(words) > 3 and not _said(sentence, shown) and len(sentence) <= LONG_LINE and any(
                    len(words & chunk) >= TOLD_WORDS * len(words) for chunk in chunks
                ):
                    places.append((item, line, number, sentence))
    scores = line_scores([sentence for *_, sentence in places], query) if places else []
    chosen, size = [], 0
    for n in sorted(range(len(places)), key=lambda n: -scores[n]):
        size += len(places[n][3])
        if scores[n] <= 0 or size > TOLD_MOST or len(chosen) >= 3:
            break
        chosen.append(n)
    parts = [
        _part_of_line(item, line, number, number) if item.kind == "section" else _part(item, item.text.split("\n"), {0, line})
        for item, line, number, _ in (places[n] for n in sorted(chosen))
    ]
    if copy:  # what the web search says and neither the first slice nor these lines do
        said = " ".join([shown, *(part.text for part in parts)])
        known = set(tokenize(said))
        missing = [
            line for line in best_lines(told, query).split("\n")
            if not _said(line, said) and (words := set(tokenize(line))) and (
                len(words & known) < TOLD_WORDS * len(words) or any(word.isdigit() and word not in known for word in words))
        ]
        if missing and (extra := copy("\n".join(missing))):
            parts.append(extra)
    room = MOST_PARTS - listed[0].slice_id.count("+") - 1  # /open joins no more than this
    return [together([listed[0], *parts[:room]]), *listed[1:]] if parts and room > 0 else listed


def together(items: list[Slice]) -> Slice:
    """Several slices opened as one. The ID names them all."""
    if len(items) == 1:
        return items[0]
    text = "\n".join(_clear_rows(item) for item in items)
    slice_id = "+".join(item.slice_id for item in items)
    path = items[0].path[:1] if any(item.kind == "table" for item in items) else items[0].path
    return replace(items[0], slice_id=slice_id, kind="section", path=path, text=text)


PAGES = re.compile(r"pages? \d.*")  # the last step of a path in a PDF
VALUE = re.compile(r"\d[\d.,]*\s?\S{1,10}(?:\s\([^()]*\d[^()]*\)(?:\[\d+\])?|\[\d+\])")  # "10.2 m (33 ft)" from a facts table
MARK = re.compile(r"\W*\w{1,5}\W*")  # "(2)" says little without its section


def _heading(item: Slice) -> str:
    """The slice's own heading, with the one above it if it says little alone."""
    steps = [step for step in item.path if step.strip() and not VALUE.fullmatch(step.strip())]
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


MONTH = r"(?:Jan|Febr?|Mar|Apr|May|June?|July?|Aug|Sept?|Oct|Nov|Dec)(?:uary|ch|il|ust|ember|ober)?"
EDITION = re.compile(rf"\b(?!{MONTH}\b)[A-Z][A-Za-z&-]+ (?:19|20)\d\d\b")


def edition(doc: Document) -> str:
    """The edition a PDF is about, such as "FOO 2031", from its title or a line of its first page."""
    if not doc.is_pdf or not doc.slices:
        return ""
    if found := EDITION.search(doc.title):
        return found.group()
    first = doc.slices[0]
    return next((line for line in (*first.path, *first.text.split("\n")) if EDITION.fullmatch(line)), "")


def content(item: Slice, edition: str = "") -> str:
    """What /open returns: the slice's own heading, a blank line, then the source text.

    A part of a yearly report rarely says which year it is about, so the edition comes first.
    """
    heading = _heading(item)
    if edition and edition not in f"{heading}\n{item.text}":
        heading = " > ".join(filter(None, (edition, heading)))
    return "\n\n".join(filter(None, (heading, _clear_rows(item))))


def _clear_rows(item: Slice) -> str:
    """The text of a table without empty cells, so that no value seems to move to another column.

    Columns without any value are left out, an empty corner gets the table's name, and other
    empty cells say so.
    """
    if item.kind != "table":
        return item.text
    header, *rows = [[cell.strip() for cell in _cells(line)] for line in item.text.split("\n")]
    full = [row for row in rows if len(row) == len(header) and sum(map(bool, row)) > 1]
    used = [n for n in range(len(header)) if not full or any(row[n] for row in full)]
    lines = []
    for number, row in enumerate([header, *rows]):
        if len(row) == len(header) and sum(map(bool, row)) > 1:
            row = [row[n] for n in used]
            if not number and not row[0]:
                row[0] = _heading(item) or BLANK
            row = [cell or BLANK for cell in row]
        else:
            row = list(filter(None, row)) if sum(map(bool, row)) == 1 else [cell or BLANK for cell in row]
        lines.append(" | ".join(row))
    return "\n".join(lines)
