"""Turn the words and ruled lines of one PDF page into reading order and tables.

    lines, tables, failed = read_page(words, rules, table_before)

Works on positions only, in points from the top left of the page.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass, field, replace

RAISED = str.maketrans("0123456789+-−–", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁻")


@dataclass
class Word:
    text: str
    x0: float
    x1: float
    top: float
    bottom: float
    base: float  # the line the letters stand on
    size: float
    bold: bool = False
    glued: bool = False  # no space before it


@dataclass
class Segment:
    """Words on one line with no wide gap between them: a line of a column, or a table cell."""

    words: list[Word]
    text: str = ""

    def __post_init__(self):
        self.x0, self.x1 = self.words[0].x0, max(w.x1 for w in self.words)
        self.top, self.bottom = min(w.top for w in self.words), max(w.bottom for w in self.words)
        self.size = max(w.size for w in self.words)
        self.text = self.text or self._joined()

    def _joined(self) -> str:
        text = self.words[0].text
        for before, word in zip(self.words, self.words[1:]):
            touching = word.glued and abs(word.x0 - before.x1) < 0.12 * before.size
            text += word.text if touching else f" {word.text}"
        return text


@dataclass
class Rule:
    """A straight line: x0 == x1 if it is vertical, top == bottom if it is horizontal."""

    x0: float
    x1: float
    top: float
    bottom: float


@dataclass
class Table:
    top: float
    x0: float
    x1: float
    header: list[str]
    rows: list[list[str]]
    columns: list[float] = field(default_factory=list)  # left edges, to match a continued table
    caption: str = ""
    header_above: bool = False  # the column names stand over the first rule


# --- lines and columns ---

MIN_COLUMN_LINES = 5


def _are_two_numbers(before: str, after: str) -> bool:
    """"3,000 3,050" is two numbers, but "25 000" may be one."""
    both = is_number(before) and is_number(after) and not after.startswith("[")
    return both and not (re.fullmatch(r"\d{1,3}", before) and re.match(r"\d{3}(?!\d)", after))


def make_rows(words: list[Word], gap: float = 1.0, cells: bool = False) -> list[list[Segment]]:
    """Words grouped by the line they stand on, cut where the gap exceeds `gap` letter sizes.

    With `cells`, numbers next to each other are kept apart too.
    """
    rows: list[list[Word]] = []
    for word in sorted(words, key=lambda w: w.base):
        if rows and word.base - rows[-1][0].base < 0.35 * min(word.size, rows[-1][0].size):
            rows[-1].append(word)
        else:
            rows.append([word])
    rows = _with_raised(rows)
    result = []
    for row in rows:
        row.sort(key=lambda w: w.x0)
        parts = [[row[0]]]
        for before, word in zip(row, row[1:]):
            space = word.x0 - before.x1
            apart = cells and space > 1 and _are_two_numbers(before.text, word.text)
            if apart or space > gap * max(word.size, before.size):
                parts.append([])
            parts[-1].append(word)
        result.append([Segment(part) for part in parts])
    return result


def _with_raised(rows: list[list[Word]]) -> list[list[Word]]:
    """Put raised small print, such as the 2 in n², on the line below, where it belongs."""
    result: list[list[Word]] = []
    for row in reversed(rows):
        rest = []
        for word in row:
            below = result[-1] if result else []
            big = next((w for w in below if -1 < word.x0 - w.x1 < 0.3 * w.size), word)
            if word.size < 0.85 * big.size and 0 < big.base - word.base < 0.8 * big.size:
                raised = word.text.translate(RAISED)
                below.append(replace(word, text=raised, size=big.size, glued=True))
            else:
                rest.append(word)
        if rest:
            result.append(rest)
    return result[::-1]


def _is_prose(segments: list[Segment], width: float) -> bool:
    """Lines of running text fill their column. Table cells mostly don't."""
    full = [s for s in segments if s.x1 - s.x0 > 0.55 * width and len(s.words) >= 3]
    return len(full) >= MIN_COLUMN_LINES and 4 * len(full) > len(segments)


def find_gutters(segments: list[Segment]) -> list[float]:
    """Where a page of running text is divided into columns, from left to right."""
    if len(segments) < 2 * MIN_COLUMN_LINES:
        return []
    starts = sorted(s.x0 for s in segments)
    left_edge, right_edge = starts[0], max(s.x1 for s in segments)
    best = None
    for x in sorted({round(x) for x in starts}):
        if bisect_left(starts, x + 3) - bisect_left(starts, x - 3) < MIN_COLUMN_LINES:
            continue
        left = [s for s in segments if s.x1 <= x - 4]
        right = [s for s in segments if s.x0 >= x - 3]
        if not (_is_prose(left, x - left_edge) and _is_prose(right, right_edge - x)):
            continue
        shared = min(left[-1].bottom, right[-1].bottom) - max(left[0].top, right[0].top)
        if shared < MIN_COLUMN_LINES * left[0].size:
            continue
        crossing = len(segments) - len(left) - len(right)
        if best is None or crossing < best[0]:
            best = (crossing, x - 3, left, right)
    if best is None:
        return []
    _, x, left, right = best
    return [*find_gutters(left), x, *find_gutters(right)]


def in_reading_order(rows: list[list[Segment]]) -> list[tuple[int, Segment]]:
    """(column, line) in the order a person reads. Column -1 spans the page."""
    gutters = find_gutters([s for row in rows for s in row])
    ordered: list[tuple[int, Segment]] = []
    columns: list[list[Segment]] = [[] for _ in range(len(gutters) + 1)]

    def end_band():
        for index, column in enumerate(columns):
            ordered.extend((index if gutters else -1, line) for line in column)
            column.clear()

    for row in rows:
        if any(s.x0 < x - 1 and s.x1 > x + 1 for s in row for x in gutters) or not gutters:
            end_band()
            ordered.append((-1, Segment([w for s in row for w in s.words])))
            continue
        parts: dict[int, list[Word]] = {}
        for segment in row:
            parts.setdefault(sum(segment.x0 > x for x in gutters), []).extend(segment.words)
        for index, words in parts.items():
            columns[index].append(Segment(words))
    end_band()
    return ordered


# --- finding tables ---

NUMBER = re.compile(r"\W{0,3}\d[\d,.\s·×⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻/–-]*(?:[KMBkx]|[a-z]{1,2})?\W{0,3}$")
YEAR = re.compile(r"(?:19|20)\d\d$")
CAPTION = re.compile(r"(?:table|tab\.|exhibit)\s*[\dA-Z]", re.I)


def is_number(text: str) -> bool:
    return bool(NUMBER.match(text)) and not YEAR.match(text)


def _full_rules(rules: list[Rule]) -> list[Rule]:
    """Horizontal rules, with touching pieces at the same height joined."""
    joined: list[Rule] = []
    flat = sorted((r for r in rules if r.top == r.bottom), key=lambda r: (round(r.top), r.x0))
    for rule in flat:
        last = joined[-1] if joined else None
        if last and abs(last.top - rule.top) < 1.5 and rule.x0 <= last.x1 + 2:
            last.x1 = max(last.x1, rule.x1)
        else:
            joined.append(Rule(rule.x0, rule.x1, rule.top, rule.bottom))
    return [rule for rule in joined if rule.x1 - rule.x0 > 40]


def find_regions(rows: list[list[Segment]], rules: list[Rule]) -> list[list[Rule]]:
    """Groups of three or more rules of equal width, from the top to the bottom of a table."""
    groups: list[list[Rule]] = []
    for rule in sorted(_full_rules(rules), key=lambda r: r.top):
        for group in groups:
            if abs(group[0].x0 - rule.x0) < 2 and abs(group[0].x1 - rule.x1) < 2:
                group.append(rule)
                break
        else:
            groups.append([rule])
    captions = [s.top for row in rows for s in row if CAPTION.match(s.text)]
    regions = []
    for group in groups:
        parts = [[group[0]]]
        for before, rule in zip(group, group[1:]):
            if any(before.top < top < rule.top for top in captions):  # the next table begins
                parts.append([])
            if not parts[-1] or rule.top - parts[-1][-1].top > 1.5:
                parts[-1].append(rule)
        regions.extend(_with_open_end(part, rules) for part in parts if len(part) >= 3)
    return regions


def _with_open_end(region: list[Rule], rules: list[Rule]) -> list[Rule]:
    """Add the lower end of a table whose column lines run on below its last rule."""
    last = region[-1]
    bottom = last.top
    upright = [r for r in rules if r.x0 == r.x1 and last.x0 - 2 <= r.x0 <= last.x1 + 2]
    for rule in sorted(upright, key=lambda r: r.top):
        if rule.top <= bottom + 5:
            bottom = max(bottom, rule.bottom)
    return [*region, Rule(last.x0, last.x1, bottom, bottom)] if bottom > last.top + 5 else region


def find_unruled(rows: list[list[Segment]]) -> list[list[Rule]]:
    """Runs of three or more close lines of separate cells with numbers, as if they had rules."""
    runs: list[list[list[Segment]]] = [[]]
    for row in rows:
        is_row = sum(is_number(s.text) for s in row[1:]) > 1
        if runs[-1] and (not is_row or row[0].top - runs[-1][-1][0].bottom > 1.5 * row[0].size):
            runs.append([])
        if is_row:
            runs[-1].append(row)
    regions = []
    for run in runs:
        if len(run) >= 3:
            cells = [s for row in run for s in row]
            x0, x1 = min(s.x0 for s in cells), max(s.x1 for s in cells)
            top, bottom = min(s.top for s in cells), max(s.bottom for s in cells)
            regions.append([Rule(x0, x1, top, top), Rule(x0, x1, bottom, bottom)])
    return regions


# --- reading a table ---


def _merge(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for x0, x1 in sorted(spans):
        if merged and x0 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], x1)
        else:
            merged.append([x0, x1])
    return [(x0, x1) for x0, x1 in merged]


def _header_size(bands: list[list[list[Segment]]]) -> int:
    """How many bands name the columns: the first, and any more that hold only names."""
    cells = [s for row in bands[0] for s in row]
    if 2 * sum(is_number(s.text) for s in cells) >= len(cells):
        return 0
    for size, band in enumerate(bands[1:], 1):
        if any(is_number(s.text) for row in band for s in row):
            return size
        if max(map(len, band)) < 2:
            break
    return 1


def _covered(segment: Segment, columns: list, walls: list[float], rules: list[Rule]) -> list[int]:
    """The columns a header cell names. A short rule under it shows how far it reaches."""
    x0, x1 = segment.x0, segment.x1
    middle = (x0 + x1) / 2
    for rule in rules:
        below = 0 <= rule.top - segment.bottom + 0.3 * segment.size < segment.size
        if below and rule.x0 - 2 <= middle <= rule.x1 + 2:
            x0, x1 = min(x0, rule.x0), max(x1, rule.x1)
    covered = {i for i, (left, right) in enumerate(columns) if x0 < right - 1 and x1 > left + 1}
    return sorted(covered | {bisect_left(walls, middle)})


def _split_over(segment: Segment, columns: list) -> list[Segment]:
    """Cut a segment whose words fall into separate columns with nothing in between."""
    parts: dict[int, list[Word]] = {}
    for word in segment.words:
        places = [i for i, (a, b) in enumerate(columns) if word.x0 < b and word.x1 > a]
        if len(places) != 1:
            return [segment]
        parts.setdefault(places[0], []).append(word)
    return [Segment(words) for words in parts.values()]


def read_table(
    words: list[Word], region: list[Rule], rules: list[Rule], above: list[list[Segment]] = ()
) -> Table | None:
    """The table between the rules, or None unless every value has one clear row and column.

    `above` holds the lines just over the first rule, which name the columns in some tables.
    """
    x0, x1 = region[0].x0, region[0].x1
    bands = []
    for start, end in zip(region, region[1:]):
        inside = [w for w in words if start.top - 1 <= (w.top + w.bottom) / 2 <= end.top + 1]
        if inside:
            bands.append(_split_at_rules(make_rows(inside, gap=0.5, cells=True), rules))
    if not bands:
        return None
    first_data = _header_size(bands)
    header_rows = [row for band in bands[:first_data] for row in band] or list(above)
    edges = _column_edges(region, rules)
    has_cells = len(edges) > 2 and len(bands) - first_data > 1
    body = [row for band in bands[first_data:] for row in _join_wrapped(band, has_cells)]
    columns = _columns(body, edges)
    if len(columns) < 2 or not body or len(body) + bool(header_rows) < 2:
        return None

    walls = [
        next((x for x in edges if a[1] <= x <= b[0]), (a[1] + b[0]) / 2)
        for a, b in zip(columns, columns[1:])
    ]
    header = [[] for _ in columns]
    short = [r for r in rules if r.top == r.bottom and r.x1 - r.x0 < 0.95 * (x1 - x0)]
    for row in header_rows:
        for segment in row:
            covered = _covered(segment, columns, walls, short)
            if len(region) == 2 and len(covered) > 1:
                return None  # without rules, a wide name could belong to any of them
            for index in covered:
                header[index].append(segment.text)
    names = [" ".join(parts) for parts in header]
    if header_rows and all(len(name) < 3 for name in names):
        return None  # a grid of short codes, not column names

    rows = []
    for row in body:
        if len(row) > 1:
            row = [part for segment in row for part in _split_over(segment, columns)]
        cells = [""] * len(columns)
        for segment in row:
            places = [i for i, (a, b) in enumerate(columns) if segment.x0 < b and segment.x1 > a]
            if len(row) == 1:
                places = [0]  # a group title across the table
            elif len(places) > 1 and not _is_centred(segment, columns, places):
                return None
            if not places or any(cells[i] for i in places):
                return None
            for index in places:
                cells[index] = segment.text
        values = [i for i, cell in enumerate(cells) if cell]
        if len(values) > 1 and not cells[0]:
            return None  # the values have no row name
        if header_rows and any(is_number(cells[i]) and i and not names[i] for i in values):
            return None  # a value has no column name
        rows.append(cells)
    if not any(sum(map(bool, cells)) > 1 for cells in rows):
        return None
    return Table(
        region[0].top,
        x0,
        x1,
        names if header_rows else [],
        rows,
        columns=[left for left, _ in columns],
        header_above=not first_data and bool(header_rows),
    )


def _is_centred(segment: Segment, columns: list, places: list[int]) -> bool:
    """A value set in the middle of several columns belongs to all of them."""
    left, right = columns[places[0]][0], columns[places[-1]][1]
    return abs((segment.x0 + segment.x1) / 2 - (left + right) / 2) < 0.06 * (right - left)


def _columns(body: list[list[Segment]], edges: list[float]) -> list[tuple[float, float]]:
    """Ruled columns if each holds one value a row, else columns by where the values stand."""
    ruled = list(zip(edges, edges[1:]))
    middles = [[(s.x0 + s.x1) / 2 for s in row] for row in body]
    if len(ruled) > 1 and all(sum(a < x < b for x in row) < 2 for row in middles for a, b in ruled):
        return ruled
    fullest = max(map(len, body), default=0)
    return _merge([(s.x0, s.x1) for row in body if len(row) == fullest for s in row])


def _column_edges(region: list[Rule], rules: list[Rule]) -> list[float]:
    """Vertical rules that run through most of the table."""
    top, bottom = region[0].top, region[-1].top
    lengths: dict[int, float] = {}
    for rule in rules:
        inside = region[0].x0 - 2 <= rule.x0 <= region[0].x1 + 2
        if rule.x0 == rule.x1 and inside:
            near = next((x for x in lengths if abs(x - rule.x0) <= 2), round(rule.x0))
            shared = min(bottom, rule.bottom) - max(top, rule.top)
            lengths[near] = lengths.get(near, 0) + max(shared, 0)
    return sorted(x for x, length in lengths.items() if length > 0.6 * (bottom - top))


def _split_at_rules(rows: list[list[Segment]], rules: list[Rule]) -> list[list[Segment]]:
    """Cut segments that a vertical rule runs through."""
    result = []
    for row in rows:
        cut = []
        for segment in row:
            middle = (segment.top + segment.bottom) / 2
            walls = sorted(r.x0 for r in rules if r.x0 == r.x1 and r.top <= middle <= r.bottom)
            parts: dict[int, list[Word]] = {}
            for word in segment.words:
                place = bisect_left(walls, (word.x0 + word.x1) / 2)
                parts.setdefault(place, []).append(word)
            cut.extend(Segment(part) for part in parts.values())
        result.append(cut)
    return result


def _join_wrapped(band: list[list[Segment]], has_cells: bool) -> list[list[Segment]]:
    """One row if only its text wraps over several lines, else each line is a row."""
    lines_with_numbers = sum(any(is_number(s.text) for s in row) for row in band)
    fullest = max(len(row) for row in band)
    starts_full = len(band[0]) == fullest and sum(len(row) == fullest for row in band) == 1
    if len(band) == 1 or lines_with_numbers > 1 or not (has_cells or starts_full):
        return band
    columns = _merge([(s.x0, s.x1) for row in band for s in row])
    cells: list[list[Word]] = [[] for _ in columns]
    for row in band:
        for segment in row:
            index = next(i for i, (a, b) in enumerate(columns) if a <= segment.x0 <= b)
            cells[index].extend(segment.words)
    return [[Segment(words) for words in cells if words]]


# --- the whole page ---


def read_page(
    words: list[Word], rules: list[Rule], before: Table | None = None
) -> tuple[list[tuple[int, Segment]], list[Table], int]:
    """(lines in reading order, tables, number of tables that could not be read reliably).

    `before` is the last table of the previous page, which may go on here without its header.
    """
    rows = make_rows(words)
    tables, failed = [], []

    def take(region: list[Rule]) -> None:
        nonlocal words
        inside = [w for w in words if _is_inside(w, region)]
        if len(make_rows(inside)) < 2:
            return
        above = _lines_above(rows, region)
        table = read_table(inside, region, rules, above)
        if table and not table.header and before and not tables and _continues(table, before):
            table.header, table.caption = before.header, before.caption
        used = set(map(id, inside))
        if table and table.header:
            if table.header_above:
                used |= {id(w) for row in above for s in row for w in s.words}
            table.caption = table.caption or _caption(rows, region)
            tables.append(table)
        else:
            lines = [Segment([w for s in row for w in s.words]).text for row in make_rows(inside)]
            failed.append(Segment(inside, "\n".join(lines)))
        words = [w for w in words if id(w) not in used]

    for region in find_regions(rows, rules):
        take(region)
    for region in find_unruled(make_rows(words)):
        take(region)
    lines = make_rows(words) + [[block] for block in failed]
    return in_reading_order(sorted(lines, key=lambda row: row[0].top)), tables, len(failed)


def _is_inside(word: Word, region: list[Rule]) -> bool:
    x, y = (word.x0 + word.x1) / 2, (word.top + word.bottom) / 2
    in_height = region[0].top <= y <= region[-1].top
    return in_height and region[0].x0 - 3 <= x <= region[0].x1 + 3


def _lines_above(rows: list[list[Segment]], region: list[Rule]) -> list[list[Segment]]:
    """Up to four close lines of separate cells standing right over a table."""
    found: list[list[Segment]] = []
    edge = region[0].top
    for row in reversed(rows):
        cells = [s for s in row if s.x0 > region[0].x0 - 5 and s.x1 < region[0].x1 + 5]
        if not cells or cells[0].bottom > region[0].top + 2:
            continue
        if len(cells) < 2 or len(found) == 4 or edge - cells[0].bottom > cells[0].size:
            break
        found.append(cells)
        edge = cells[0].top
    return found[::-1]


def _continues(table: Table, before: Table) -> bool:
    return len(table.columns) == len(before.columns) and all(
        abs(a - b) < 8 for a, b in zip([table.x0, table.x1], [before.x0, before.x1])
    )


def _caption(rows: list[list[Segment]], region: list[Rule]) -> str:
    """The nearest "Table 3: ..." line just above or below the table."""
    top, bottom, x0, x1 = region[0].top, region[-1].top, region[0].x0, region[0].x1
    near = [
        (min(abs(s.bottom - top), abs(s.top - bottom)), s.text)
        for row in rows
        for s in row
        if CAPTION.match(s.text) and s.x0 < x1 and s.x1 > x0
    ]
    distance, text = min(near, default=(99, ""))
    return text if distance < 60 else ""
