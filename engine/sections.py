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
from collections.abc import Iterable, Sequence
from dataclasses import replace

from .extract import DATE, NOTICE, SLICE_CHARS, YEAR, count_tokens, parse_date, sentence_ends
from .models import Document, Slice
from .rank import (
    CORE,
    EVENTS,
    FILING,
    figures_score,
    is_named,
    line_scores,
    MAIN_TABLE,
    named_columns,
    named_rows,
    placed_rows,
    NEAR,
    PRICE,
    SAME,
    STOPWORDS,
    tokenize,
    UNIT_PRICE,
    YEARS,
)
from .rerank import LINK_LISTS, Scored, is_sidebar, pieces
from .sources import asked_release, two_releases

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
    plain = re.sub(DATE, " ", query)
    if two := two_releases(query):
        named = [version for version in map(VERSION.search, two[1:]) if version]
    else:
        named = [*VERSION.finditer(plain)][:1] if re.search(r"\breleased?\b", query, re.I) else []
    if not NEWEST.search(query) and not named:
        return []
    asked = re.search(rf"\bas of {DATE}", query, re.I)
    limit = parse_date(asked.group(1)) if asked else None
    major = re.search(r"\b(\d+)\.x\b", query)
    found: dict[tuple[int, ...], tuple[Slice, int | None]] = {}
    supported = set()  # versions marked as long-term support
    for item in slices:
        if is_sidebar(item):
            continue
        heading = item.path[-1] if item.path else ""
        lines = item.text.split("\n")
        columns = _cells(lines[0]) if item.kind == "table" else []
        for number, line in [(None, heading), *enumerate(lines)]:
            if len(line) > DATED_LINE or TRIAL.search(line):
                continue
            version = VERSION.search(re.sub(DATE, " ", line))
            told = re.search(r"\brelease", line, re.I) or len(line) < 30 and re.search(r"\breleas", heading, re.I)
            if not version and told and not TRIAL.search(heading):
                version = VERSION.search(re.sub(DATE, " ", heading))
            day = _release_day(line, columns)
            if not version or not day or limit and day > limit:
                continue
            parts = tuple(int(part or 0) for part in version.groups())
            if major and parts[0] != int(major.group(1)) or FIRST.search(query) and parts[2]:
                continue
            if named and not any(
                tuple(map(str, parts))[: one.lastindex] == one.groups()[: one.lastindex] for one in named
            ):
                continue
            known = found.setdefault(parts, (item, number))
            if known[1] is number is None and len(item.text) > len(known[0].text):
                found[parts] = item, number  # the text under a heading, not a menu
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


RELEASED = re.compile(rf"^(?:release date|released(?: on)?|date of release|publication date)\s*:?\s*{DATE}", re.I)


def _known_day(slices: Sequence[Slice], query: str) -> list[Slice]:
    """The line that states the day the asked release is known to have come out."""
    release = asked_release(query)
    if not release or not release.day:
        return []
    named = re.compile(rf"(?<![\d.]){re.escape(release.version)}(?!\d)")
    places = []
    for item in slices:
        lines = item.text.split("\n")
        for number, line in enumerate(lines):
            if len(line) <= LONG_LINE and any(parse_date(found) == release.day for found in re.findall(DATE, line)):
                near = named.search(line) or named.search(" ".join((*item.path, *lines[max(0, number - 2) : number + 3])))
                places.append((bool(named.search(line)) + bool(near), -len(places), item, number))
    if not places:
        return []
    _, _, item, number = max(places, key=lambda place: place[:2])
    lines = item.text.split("\n")
    chosen = {0, number} if item.kind == "table" else set(range(max(0, number - 1), min(number + 3, len(lines))))
    return [item if len(item.text) <= SMALL_SECTION else _part(item, lines, chosen)]


def _release_line(slices: Sequence[Slice], query: str) -> list[Slice]:
    """On the notes of one release: the line that gives its day."""
    if not (NEWEST.search(query) or re.search(r"\breleased?\b", query, re.I)):
        return []
    for item in slices[:TOP]:
        lines = item.text.split("\n")
        for number, line in enumerate(lines):
            if len(line) < DATED_LINE and RELEASED.search(line):
                return [item if len(item.text) <= SMALL_SECTION else _part(item, lines, range(number, min(number + 2, len(lines))))]
    return []


# --- court cases ---

CITED = re.compile(r"\b\d+ (?:U\.? ?S\.?|F\.(?: ?\dd| ?\dth| ?Supp\.)|S\. ?Ct\.)[^(]{0,40}\([^)]*\d{4}\)", re.I)


def _key_sentence(first: Slice, slices: Sequence[Slice], query: str) -> Slice:
    """The part of an opinion shown first, with the sentence closest to what is asked about the case."""
    cited = CITED.search(query)
    asked = query[cited.end() :].strip() if cited else ""
    if len(asked.split()) < 4 or first.kind != "section":
        return first
    places = [
        (item, line, number, sentence) for item in slices if item.kind == "section" and not item.minor
        for line, text in enumerate(item.text.split("\n")) for number, sentence in enumerate(_sentences(text))
        if 40 < len(sentence) <= LONG_LINE
    ]
    scores = line_scores([sentence for *_, sentence in places], asked) if places else []
    best = sorted(range(len(places)), key=lambda n: -scores[n])[:2]
    parts = [_part_of_line(*places[n][:3], places[n][2]) for n in best if places[n][3] not in first.text]
    return together([first, *parts[: MOST_PARTS - first.slice_id.count("+") - 1]]) if parts else first



DECISIVE = re.compile(  # the steps of a case that matter, not the briefs and motions
    r"Petitions?\b.* filed\b|Petitions? (?:GRANTED|DENIED)|Argued\.|Judgment\b|Adjudged\b|Writs? of certiorari\b"
    r"|.*\bdelivered the opinion\b|.*\bopinion per curiam\b", re.I | re.S
)


def _case_steps(slices: Sequence[Slice]) -> list[Slice]:
    """On the page of a Supreme Court case: what it is, and the days it was filed, argued and decided."""
    if not slices or not ("\nDocketed: |" in slices[0].text and "\nLower Ct: |" in slices[0].text):
        return []
    found = [slices[0]]
    for item, before in zip(slices[1:], slices):
        lines = item.text.split("\n")
        steps = [n for n, line in enumerate(lines) if DECISIVE.match(line)]
        if steps and steps[0] == 0 and before is not slices[0]:  # its day ends the slice before
            last = before.text.split("\n")
            if found[-1].slice_id.partition("~")[0] == before.slice_id:
                found.pop()
            chosen = {len(last) - 1} | {n for m, line in enumerate(last) if DECISIVE.match(line) for n in (max(0, m - 1), m)}
            found.append(_part(before, last, chosen))
        if steps:
            found.append(_part(item, lines, {n for step in steps for n in (max(0, step - 1), step)}))
    return [together([found[0], *found[1:][1 - MOST_PARTS:]])]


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
            return [together(found)]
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


# --- facts about a person or a place ---

FACT = re.compile(
    r"\b(?:birth|born|biography|namesake|named|design(?:ed|er)?|architect|founde[dr]|founding|opened|opening"
    r"|dedicat\w+|launch\w*|prize|laureate|inventor)\b", re.I)
KIN = r"(?:father|mother|son|daughter|husband|wife|widow|brother|sister|(?:son|father)-in-law)"
SAYS = {  # what a question asks for: how a sentence says it
    re.compile(rf"\b{KIN}\b", re.I): re.compile(rf"\b{KIN}\b", re.I),
    re.compile(r"\bco-?(?:recipient|laureate|winner|founder)|\bshared\b|\bjoint", re.I):
        re.compile(r"\bshar(?:ed|ing)\b[^.]{0,80}\b(?:prize|award)[^.]{0,80}\bwith\b|\b(?:prize|award)[^.]{0,60}\bshared with\b"
                   r"|\bjoint(?:ly)?\b[^.]{0,40}\b(?:award|prize|winner|found)|\btogether with\b[^.]{0,80}\b(?:prize|award|found)"
                   r"|\bco-?(?:recipient|laureate|winner|founder)", re.I),
    re.compile(r"\bnamesake|\bnamed\b", re.I): re.compile(r"\bnamed (?:\w+ )?(?:after|for|in)\b|\bin hono(?:u)?r of\b", re.I),
    re.compile(r"\bdesign|\barchitect\b", re.I): re.compile(r"\bdesigned (?:by|the)\b|\bdesigner\b|\barchitect\b", re.I),
    re.compile(r"\bprize|\blaureate", re.I): re.compile(r"\bprizes?\b.{0,80}\b(?:19|20)\d\d\b|\b(?:19|20)\d\d\b.{0,80}\bprizes?\b", re.I),
}
ROWS = {  # the same in a table of facts
    re.compile(r"\bnamesake|\bnamed\b", re.I): re.compile(r"^(?:named (?:after|for)|namesake|etymology|eponym)$", re.I),
    re.compile(r"\bdesign|\barchitect\b", re.I): re.compile(r"^(?:architects?|designers?|designed by|design by)(?:\(s\))?$", re.I),
    re.compile(r"\bchief engineer|\bstructural engineer", re.I): re.compile(r"^(?:chief |structural )?engineers?$|^engineering design by$", re.I),
}
UNIT = r"\d[\d,.]*[\s\u00a0-]?(?:m|ft|km|mi|metres?|meters?|feet|foot|kilomet(?:re|er)s?|miles?|kg|tonnes?|tons?|lb|pounds?)\b"
MEASURES = [  # what a question measures, the row that says it, and how a sentence says it
    (re.compile(rf"\bhow (?:{asks})\b|\b(?:{name}) of (?:the )?[A-Z]", re.I), re.compile(rf"^(?:{name})\b.{{0,20}}$", re.I),
     re.compile(rf"(?:{says}).{{0,60}}{UNIT}|{UNIT}.{{0,40}}(?:{says})", re.I))
    for asks, name, says in (
        ("tall|high", "(?:total |architectural |structural )?height|elevation|roof|tip", r"\btall\b|\bhigh\b|\bheight\b|\belevation\b"),
        ("long is|long was", "(?:total )?length", r"\blong\b|\blength\b"),
        ("deep", "(?:max\\.? |maximum |average )?depth", r"\bdeep\b|\bdepth\b"),
        ("heavy|much does", "weight|mass", r"\bweigh\w*\b|\bmass\b"),
        ("wide", "width", r"\bwide\b|\bwidth\b"),
    )
]
MEASURES.append((
    re.compile(r"\bpopulation of\b|\bhow many people live\b", re.I), re.compile(r"^population\b", re.I),
    re.compile(r"\bpopulation\b.{0,60}\d[\d,.]{4,}|\d[\d,.]{4,}.{0,30}\b(?:people|inhabitants|residents)\b", re.I)))
WHEN = re.compile(r"\b(?:when|year|date)\b", re.I)
TOP = 8  # how many slices the head of an article takes
AWARD = re.compile(r"[\w ,.'()-]{0,60}\b(?:prize|award|medal)\b[\w ,.'()-]{0,40}\b(?:19|20)\d\d$", re.I)  # "Nobel Peace Prize 1917"
TOPIC = re.compile(r"\b(?:names?|naming|etymology|opening|dedication|launch|design)\b", re.I)
HATNOTE = re.compile(r"this (?:article|page) |for (?:other|the) |in this ", re.I)
LONG_LINE = 1000  # characters
LEAD = 700  # characters of the first paragraph


def _facts(slices: Sequence[Slice], query: str, page_title: str) -> list[Slice]:
    """For a question about a birth, an opening or a prize: the first paragraph of the article,
    the rows of its facts table, and the sentence that says what these two don't."""
    asked = {SAME.get(word) for word in tokenize(query)} & {*EVENTS, "awarded"}
    measures = [(row, says) for asks, row, says in MEASURES if asks.search(query)]
    if not (FACT.search(query) or measures or asked and WHEN.search(query)) or re.search(r"\bv\. ", query):
        return []
    lead = _lead(slices[:TOP], page_title)
    if not lead:
        return []
    found = [lead]
    for item in slices[:TOP]:
        lines = item.text.split("\n")
        rows = _fact_rows(lines, asked, item.kind == "table")
        if item.kind == "table":
            named = [row for asks, row in ROWS.items() if asks.search(query)]
            rows += [n for n, line in enumerate(lines) if n not in rows
                     and any(row.match(_cells(line)[0].split(" / ")[-1].strip()) for row in named)]
            rows += [n for n, line in enumerate(lines) if n not in rows and re.search(r"\d", line.partition(" | ")[2])
                     and any(row.match(step.strip()) for row, _ in measures for step in _cells(line)[0].split(" / "))][:3]
        if rows := sorted(rows):
            found.append(_part(item, lines, rows))
            break
    if re.search(r"\bprize|\blaureate|\baward", query, re.I):
        for item in slices[:TOP]:
            lines = item.text.split("\n")
            named = [n for n, line in enumerate(lines) if AWARD.match(line)][:1]
            if named and not any(lines[named[0]] in part.text for part in found):
                found.append(_part(item, lines, named))
                break
    wanted = [NEAR[event] for event in EVENTS if event in asked]
    wanted += [says for asks, says in SAYS.items() if asks.search(query)] + [says for _, says in measures]
    formal = re.search(r"\bofficial|\bdate\b", query, re.I)
    for says in wanted:
        text = "\n".join(part.text for part in found)
        if formal and says in NEAR.values() and "official" not in text.lower():
            exact = [re.compile(rf"^(?=.*{more})(?=.*(?:{says.pattern}))", re.I | re.S)
                     for more in (r"\bofficially\b", DATE)]  # a whole date beats a year
            if not re.search(DATE, text) and (
                part := _sentence(slices, query, exact[0]) or _sentence(slices, query, exact[1])
            ):
                found.append(part)
                continue
        if not says.search(text) and (part := _sentence(slices, query, says)):
            found.append(part)
    return [together(found[:MOST_PARTS])]


BORN = re.compile(r"^born:? .*\b1[0-9]\d\d\b|^born:? .*\b20\d\d\b", re.I | re.M)


def _born(slices: Sequence[Slice], query: str) -> list[Slice]:
    """For a question about a birth: the part of a page of facts with a line such as "Born: 8 May 1828, Dorn"."""
    if not re.search(r"\bbirth|\bborn\b", query, re.I):
        return []
    return [item for item in slices[:TOP] if item.kind == "section" and BORN.search(item.text) and len(item.text) <= LONGEST][:1]


def _fact_rows(lines: list[str], asked: set[str], is_table: bool) -> list[int]:
    """Rows such as "Born | 1815", or two short lines that say the same."""
    found: list[int] = []
    for number, line in enumerate(lines):
        name, *values = _cells(line) if is_table else (line, *lines[number + 1 : number + 2])
        name = name.split(" / ")[-1]  # after the group it stands in
        if len(name) > 40 or not asked & {SAME.get(word) for word in tokenize(name)} or values[:1] == [name]:
            continue
        if is_table and "".join(values) or values and len(values[0]) < 80 and re.search(YEARS, values[0]):
            found.extend([number] if is_table else [number, number + 1])
    return found


BEGAN = re.compile(r"(?!\W*\d)[^.;:]{3,160}\b(?:was|were) (?:launched|opened|built)\b")  # not "1764: The hall was built"


def _lead(slices: Sequence[Slice], page_title: str) -> Slice | None:
    """The first paragraph of an article: it names its subject and says what that is."""
    subject = set(tokenize(re.split(r"\s[-–—|]\s", page_title)[0]))
    for item in slices:
        lines = item.text.split("\n") if item.kind == "section" else []
        for number, line in enumerate(lines):
            if len(line) < 60 or not subject & set(tokenize(line[:40])) or HATNOTE.match(line):
                continue
            if re.search(r"\b(?:is|was|are|were) (?:an?|the|one|founded|established|created)\b", line[:500]) or BEGAN.match(line):
                sentences = _sentences(line)
                last = 0
                while last + 1 < len(sentences) and len(" ".join(sentences[: last + 2])) <= LEAD:
                    last += 1
                return _part_of_line(item, number, 0, last)
    return None


def _sentence(slices: Sequence[Slice], query: str, says: re.Pattern) -> Slice | None:
    """The sentence that says what is asked for and shares most with the question."""
    places = [
        (item, line, number, sentence)
        for item in slices
        if item.kind == "section" and not is_sidebar(item)
        and not any(LINK_LISTS.match(step) for step in item.path[1:])
        for line, text in enumerate(item.text.split("\n"))
        for number, sentence in enumerate(_sentences(text) if len(text) > 40 else ())
        if len(sentence) <= LONG_LINE and says.search(sentence)
    ]
    if not places:
        return None
    scores = line_scores([sentence for *_, sentence in places], query)
    best = max(scores)
    for n, (item, *_) in enumerate(places):  # a section such as "Naming" or "Opening" is about it
        about = bool(item.path and TOPIC.search(item.path[-1]))
        head = len(item.path) < 2 and any(item is one for one in slices[:TOP])  # the introduction
        scores[n] += best * max(about, 0.8 * head)
    item, line, number, sentence = places[max(range(len(places)), key=lambda n: (scores[n], -n))]
    unclear = number > 0 and (
        re.match(r"(?:it|he|she|this|they|these|the name)\b", sentence, re.I)
        or re.search(rf"\b(?:his|her) (?:late |eldest |only )?{KIN}\b", sentence, re.I))  # whose, says the one before
    return _part_of_line(item, line, number - bool(unclear), number)


# --- what a version changed ---

IN_VERSION = re.compile(
    r"\b(?:start(?:ing|s) (?:with|in|from)|since|from|in|by|requires?|until|as of|with) [A-Z][\w+#.]* v?\d+\.\d+", re.I)


def _by_version(slices: Sequence[Slice], query: str) -> list[Slice]:
    """For a question about versions: the sentences that say what holds from which one."""
    if not re.search(r"\bversions?\b", query, re.I) or VERSION.search(query):
        return []
    found: list[Slice] = []
    left = list(slices)
    while len(found) < 3 and (part := _sentence(left, query, IN_VERSION)):
        found.append(part)
        base = part.slice_id.partition("~")[0]
        left = [_without(item, part.text) if item.slice_id == base else item for item in left]
    order = {item.slice_id: n for n, item in enumerate(slices)}
    found.sort(key=lambda part: order[part.slice_id.partition("~")[0]])
    whole: list[Slice] = []
    for part in found:
        whole.append(part)
        base, _, place = part.slice_id.partition("~")
        lines = slices[order[base]].text.split("\n")
        after = int(place.partition(":")[0]) + 1
        if part.text.endswith(":") and after < len(lines) and len(lines[after]) < 200:
            whole.append(_part(slices[order[base]], lines, [after]))  # what it introduces
    return [together(whole)] if len(found) > 1 else []


def _with_version(first: Slice, slices: Sequence[Slice], query: str) -> Slice:
    """The first slice, with the version a proposal names at its top, such as "Fern-Version: 3.8"."""
    if not re.search(r"\bversions?\b", query, re.I) or first.slice_id.count("+") + 1 >= MOST_PARTS:
        return first
    for item in slices[:3]:
        lines = item.text.split("\n")
        for number, line in enumerate(lines[:-1]):
            if re.fullmatch(r"[A-Z]\w+-Version:?", line.strip()) and re.fullmatch(r"\d+(?:\.\d+)+", lines[number + 1].strip()):
                return together([first, _part(item, lines, [number, number + 1])])
    return first


def _without(item: Slice, text: str) -> Slice:
    """A slice with some of its text blanked out, so that it is not found twice."""
    return replace(item, text=item.text.replace(text, "x" * len(text)))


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


# --- a product, asked about in general ---

GENERAL = set("launch production readiness review overview paid plan pricing price limit quota security docs documentation".split())
LIMITS = {  # the limits a program meets first
    "memory": re.compile(r"\bmemory\b", re.I),
    "time": re.compile(r"\btime-?outs?\b|\bduration\b|\bmaximum time\b|\bcpu time\b", re.I),
    "processor": re.compile(r"\bv?cpus?\b(?! time)", re.I),
    "concurrency": re.compile(r"\bconcurren", re.I),
    "size": re.compile(r"\b(?:item|message|payload|object|record|document) size\b", re.I),
}
APART = re.compile(r"\b(?:isolat\w+|sandbox\w*|separate\w*|own|virtuali[sz]ed)\b", re.I)
WHOSE = re.compile(r"\b(?:tenants?|customers?|accounts?|process|memory|workloads?|functions?|containers?|virtual machines?|(?:micro)?vms?|jobs?)\b", re.I)
PATCH = re.compile(r"\b(?:patch\w*|security updates?|security fix\w*)\b", re.I)
PACE = re.compile(r"\b(?:hours?|days?|weekly|automatic\w*|within|regular\w*|continuous\w*)\b", re.I)
FREE = re.compile(r"\bfree (?:each|every|per|a) month\b|\bfirst (?:[\d,.]+ )?(?:million|thousand)\b.{0,60}\bfree\b|\bfree\b.{0,60}\bper month\b|\bfirst [\d,.]+ .{0,80}\bfree\b|\bfree tier (?:includes|provides)\b", re.I)


def _overview(slices: Sequence[Slice], query: str, page_title: str) -> list[Slice]:
    """What a page on prices, limits or security tells about a product, if nothing more was asked."""
    title = set(tokenize(page_title)) | {word for item in slices[:3] for word in tokenize(" ".join(item.path[:1]))}
    review = bool(re.search(r"\breview\b", query, re.I))
    if not slices or len(set(tokenize(query)) - title - GENERAL - STOPWORDS) > review:
        return []
    if re.search(r"\bpric(?:e|es|ing)\b", page_title, re.I):
        table = next((item for item in slices if figures_score(item, query, page_title) >= MAIN_TABLE), None)
        found = _own_table(table, slices, query) if table else _prices(slices)
    elif re.search(r"\b(?:limits?|limitations|quotas?)\b", page_title, re.I):
        figures = (item for item in slices if item.kind == "table" and figures_score(item, query, page_title))
        found = _limits(slices) or [_figures(item, query, LONG_PAGE + 1) for item in figures][:1]
    elif re.search(r"\bsecur\w+", page_title, re.I):
        found = _security(slices)
    elif re.search(r"\bencrypt\w+", page_title, re.I):
        found = _security(slices, ((OWN_KEY, ENCRYPTS),))
    else:
        found = _limits(slices) if review else []
    return [together(found[:MOST_PARTS])] if found else []


def _own_table(table: Slice, slices: Sequence[Slice], query: str) -> list[Slice]:
    """The product's own price table, after the line that gives the price of the plan itself."""
    for item in slices:
        for number, line in enumerate(item.text.split("\n") if item.kind == "section" else ()):
            if BASE_PRICE.search(line) and len(line) <= SMALL_SECTION and not is_sidebar(item):
                return [_part(item, item.text.split("\n"), [number]), _figures(table, query, LONG_PAGE + 1)]
    return [_figures(table, query, LONG_PAGE + 1)]


EACH = re.compile(r"([$€£¥]\s?\d[\d.,]*)\s*(?:usd\s*)?(?:/|per|for every)\s*\w", re.I)


BILLED = {  # what a free amount is about
    "calls": re.compile(r"\b(?:requests?|executions?|invocations?|calls|operations|reads|writes)\b", re.I),
    "compute": re.compile(r"\bv?cpu\b|\bcompute\b|\bgb-s", re.I),
    "memory": re.compile(r"\b(?:ram|memory|gib-seconds?)\b", re.I),
    "storage": re.compile(r"\bstorage\b|\bstored\b", re.I),
    "traffic": re.compile(r"\b(?:transfer|egress|bandwidth)\b", re.I),
}


def _free(slices: Sequence[Slice]) -> list[Slice]:
    """The free amounts of the section that covers most of what is billed."""
    best: tuple[int, list[Slice]] = 0, []
    for item in slices:
        lines = item.text.split("\n")
        rows = [n for n, line in enumerate(lines) if len(line) <= LONG_LINE and FREE.search(line)][:4]
        kinds = {kind for n in rows for kind, says in BILLED.items() if says.search(lines[n])}
        if len(kinds) > best[0]:
            best = len(kinds), [_part(item, lines, rows)]
    return best[1]


def _prices(slices: Sequence[Slice]) -> list[Slice]:
    """The free amounts and the first unit prices, on a page that has no table of them."""
    free = _free(slices)
    prices: list[Slice] = []
    known: set[str] = set()
    for item in slices:  # a price told with its free amount says more than a sum in an example
        lines = item.text.split("\n")
        for number, line in enumerate(lines):
            price = EACH.search(line) if len(line) <= SMALL_SECTION and FREE.search(line) else None
            if price and price.group(1) not in known and len(prices) < 2 and not any(line in part.text for part in free):
                prices.append(_part(item, lines, [number]))
                known.add(price.group(1))
    for item in slices:
        lines = item.text.split("\n")
        for number, line in enumerate(lines):
            if len(line) > LONG_LINE or any(line in part.text for part in free):
                continue
            price = None
            after = next((n for n in (number + 1, number + 2) if n < len(lines) and PRICE.match(lines[n])), 0)
            if after and re.search(r"\(?per [\w -]+\)?$", line) and len(prices) < 4:
                label = line.lower()
                if label not in known:
                    prices.append(_part(item, lines, range(number, after + 1)))
            elif (price := EACH.search(line)) and len(prices) < 4:
                label = price.group(1)
                if label not in known:
                    prices.append(_part(item, lines, [number]))
            else:
                continue
            known.add(label)
    found, size = [], 0
    for part in (*free, *prices):
        size += len(part.text)
        if size <= LONGEST:
            found.append(part)
    return found


def _limits(slices: Sequence[Slice]) -> list[Slice]:
    """The rows on memory, time, processor and concurrency, wherever they stand on the page."""
    best: dict[str, tuple[int, Slice, int]] = {}
    for item in slices:
        lines = item.text.split("\n") if item.kind == "table" else []
        for number, line in enumerate(lines[1:], 1):
            cells = _cells(line)
            named = " ".join(cells[:2] if len(cells) > 3 else cells[:1])
            for kind, says in LIMITS.items():  # the shortest name is the most general one
                if says.search(named) and re.search(r"\d", line) and (
                    kind not in best or len(named.split()) < best[kind][0]
                ):
                    best[kind] = len(named.split()), item, number
    rows: dict[str, tuple[Slice, set[int]]] = {}
    for _, item, number in best.values():
        rows.setdefault(item.slice_id, (item, {0}))[1].add(number)
    if len(best) < 2:
        return []
    if len(rows) == 1 and len(next(iter(rows.values()))[0].text) <= FIGURES_TABLE:
        found = [next(iter(rows.values()))[0]]  # one table says it all
    else:
        found = [_part(item, item.text.split("\n"), numbers) for item, numbers in rows.values()]
    return found + _raised(slices)


RAISED = re.compile(  # "You can raise this limit to 5 minutes"
    r"\b(?:raise|increase|extend|configure|set)\b[^.]{0,60}\b(?:up )?to (?:a maximum of )?\d[\d,.]* (?:seconds|minutes|hours)\b", re.I)


def _raised(slices: Sequence[Slice]) -> list[Slice]:
    """The sentence that says how far the time limit can be raised: a table often gives only a short form."""
    for item in slices:
        for line, text in enumerate(item.text.split("\n") if item.kind == "section" and not item.minor else ()):
            for number, sentence in enumerate(_sentences(text)):
                if len(sentence) <= DATED_LINE and RAISED.search(sentence):
                    start = max(number - 1, 0) if re.search(r"\bth(?:is|ese)\b", sentence, re.I) else number
                    return [_part_of_line(item, line, start, number)]
    return []


BARRIER = re.compile(  # what really keeps customers apart
    r"\b(?:hypervisors?|virtuali[sz]\w+|hardware-backed|micro-?vms?|virtual machines?|firecracker|kvm|(?:inside|in|into|v8) isolates)\b", re.I)
OWN_KEY = re.compile(r"\bcustomer[- ](?:managed|provided|supplied|owned)\b|\b(?:bring )?your own (?:\w+ )?keys?\b|\bbyok\b", re.I)
ENCRYPTS = re.compile(r"\b(?:encrypt\w*|keys?|at rest|optional\w*|instead|can|data|variables|secrets)\b", re.I)


def _weight(sentence: str, first: re.Pattern, second: re.Pattern) -> int:
    """How much a sentence tells: more words of both kinds, about the product itself."""
    text = sentence.lower()
    told = len(set(first.findall(text))) + len(set(second.findall(text)))
    barrier = first is APART and 3 * bool(BARRIER.search(text))
    listed = first is OWN_KEY and 4 * (not re.search(r"[.!?]\W*$", text))  # only a list of topics
    listed += first is OWN_KEY and 2 * bool(re.search(r"\balso\b", text))  # a remark on something else
    return told + barrier - listed + 2 * bool(re.search(r"\b(?:we|our|us)\b", text)) + 2 * bool(re.search(r"\bhours?\b", text))


def _with_subject(sentences: list[str], number: int) -> int:
    """Where to start, so that "This key" comes with the sentence that says which one."""
    start = number
    while start and number - start < 2 and re.search(r"^(?:it|this|these|they|such)\b|\bthose \w+", sentences[start], re.I):
        start -= 1
    return start


ENCRYPTED = re.compile(r"\bencrypt\w*\b", re.I)
AT_REST = re.compile(r"\b(?:at rest|by default|server-side|owned key)\b", re.I)


def _security(slices: Sequence[Slice], topics=((APART, WHOSE), (PATCH, PACE), (OWN_KEY, ENCRYPTS))) -> list[Slice]:
    """How customers are kept apart, how fast fixes are applied, and whose keys encrypt the data."""
    found = []
    for first, second in topics:
        places = []
        for item in slices:
            if item.kind != "section" or item.minor:
                continue
            for line, text in enumerate(item.text.split("\n")):
                sentences = _sentences(text) if len(text) > 40 else []
                for number, sentence in enumerate(sentences):
                    if len(sentence) <= LONG_LINE and first.search(sentence) and second.search(sentence):
                        start = _with_subject(sentences, number)
                        told = " ".join(sentences[start : number + 1])
                        places.append((_weight(told, first, second), item, line, start, number, len(sentences) - 1))
        if places:
            _, item, line, start, number, end = max(places, key=lambda place: place[0])
            found.append(_part_of_line(item, line, start, number if start < number else min(number + 1, end)))
    if not found or topics[-1][0] is OWN_KEY and not any(OWN_KEY.search(part.text) for part in found):
        if topics[-1][0] is not ENCRYPTED:  # nobody's own key: then how the data is encrypted at all
            found += _security(slices, ((ENCRYPTED, AT_REST),))
    return found


# --- the outline ---

FEW, SOME = 4, 6  # slices listed for a long page, and for a short one, whose real text must all stay in reach
CLOSE = 0.6  # a slice of a long page is listed if it scores this much of the best
NEARBY = 12  # how many slices are searched for a text that belongs to a price table
BASE_PRICE = re.compile(
    r"\b(?:minimum|base|flat|starts? at|per (?:month|user|seat|year)|monthly)\b.{0,60}[$€£¥]\s?\d"
    r"|[$€£¥]\s?\d.{0,40}\b(?:per|a|/) ?(?:month|user|seat|year)\b", re.I)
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
    first = (
        _case_steps(slices)
        or _known_day(slices, query)
        or _release_slices(slices, query)
        or _release_line(slices, query)
        or _definition(slices, query)
        or _overview(slices, query, page_title)
        or _facts(slices, query, page_title)
        or _born(slices, query)
        or _by_version(slices, query)
        or _named_section(ranked, slices, query)
    )
    special = bool(first)
    taken = {part.partition("~")[0] for item in first for part in item.slice_id.split("+")}
    for found in listed:
        if found.item.slice_id in taken:
            continue
        if figures_score(found.item, query, page_title):
            first.append(_figures(found.item, query, tokens))
        else:
            first.append(focus(found.item, query, tokens, found.part))
    if first and not special and first[0].kind == "section":
        first[0] = _with_next_best(first[0], ranked, query, tokens)
    if first:
        first[0] = _key_sentence(first[0], slices, query)
        first[0] = _with_version(first[0], slices, query)
    if first and PRICE.search(first[0].text) and figures_score(first[0], query, page_title):
        first[0] = _with_base_price(first[0], ranked, query, tokens)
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


def states_rows(listed: list[Slice], query: str) -> bool:
    """True if the first slice is a company's table with the asked rows: nothing needs to be added."""
    return bool(listed and listed[0].kind == "table" and FILING.search(query) and named_rows(listed[0].text.split("\n"), query))


def _said(sentence: str, shown: str) -> bool:
    """True if this sentence, or one with the same words and figures, is shown already."""
    words = set(tokenize(sentence))
    return sentence in shown or any(len(words & set(tokenize(other))) >= 0.9 * len(words) for line in shown.split("\n") for other in _sentences(line))


def with_told(
    listed: list[Slice], slices: Sequence[Slice], told: str, query: str, copy: Slice | None = None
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
        lines = copy.text.split("\n")
        ranks = line_scores(lines, query)
        top = [lines[n] for n in sorted(range(len(lines)), key=lambda n: -ranks[n])[:3]]
        numbers = {number for line in top for number in re.findall(r"\d[\d,.]*\d|\d", line)}
        words = set(tokenize(copy.text))
        if any(number not in said for number in numbers) or len(words & set(tokenize(said))) < TOLD_WORDS * len(words):
            parts = [copy]
    room = MOST_PARTS - listed[0].slice_id.count("+") - 1  # /open joins no more than this
    return [together([listed[0], *parts[:room]]), *listed[1:]] if parts and room > 0 else listed


def _with_base_price(table: Slice, ranked: Sequence[Scored], query: str, tokens: int) -> Slice:
    """A price table together with the short text that names the price of the plan itself."""
    if re.match(r"t-p\d", table.slice_id):
        return table  # /open reads a PDF only up to the page of the first ID
    for found in ranked[:NEARBY]:
        if found.item.kind == "section" and BASE_PRICE.search(found.part):
            text = focus(found.item, query, max(tokens, LONG_PAGE + 1), found.part)
            if BASE_PRICE.search(text.text) and len(text.text) <= SMALL_SECTION:
                return together([text, table])
    return table


def _figures(table: Slice, query: str, tokens: int) -> Slice:
    """A table of prices or limits: whole, or the rows on memory, time and the like."""
    lines = table.text.split("\n")
    if len(table.text) <= FIGURES_TABLE:
        return table
    core = [n for n, line in enumerate(lines) if n and CORE.search(line.split(" | ")[0])]
    if table.kind == "table" and core and not named_rows(lines, query):
        return _part(table, lines, {0, *core[:FEW_ROWS]})
    return focus(table, query, tokens)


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
