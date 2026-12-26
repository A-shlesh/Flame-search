"""Read charts on web pages: SVG text, chart data in scripts, and image descriptions.

    read_svg(node), read_scripts(text), describe(text)

A value is given only if it is written in the page and clearly belongs to one label.
Otherwise the chart says that its values can't be read. Nothing is measured or guessed.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass

from .pdf_layout import is_number

UNREAD = "[The values of this chart are not written in the page, so they can't be read.]"
UNPAIRED = "[Which value belongs to which label can't be read from this chart.]"
CHART_WORDS = re.compile(
    r"\b(?:charts?|graphs?|plots?|histograms?|scatter ?plots?|heat ?maps?|infographics?)\b", re.I
)
MAX_POINTS = 2000


@dataclass
class Chart:
    title: str
    lines: list[str]  # one line per label, with its values
    header: str = ""  # what the values in each line are


def describe(text: str) -> Chart | None:
    """A chart that is only a picture: its description, and a note that values are missing."""
    text = " ".join(text.split())
    return Chart(text[:200], [text, UNREAD]) if CHART_WORDS.search(text) else None


# --- SVG ---


@dataclass
class _Label:
    text: str
    x: float
    y: float
    anchor: str
    group: int


SHIFT = re.compile(r"translate\(\s*(-?[\d.]+)(?:[\s,]+(-?[\d.]+))?\s*\)")
SHAPES = "rect, circle, path, line, polyline, polygon, ellipse"


def _number(value: str | None) -> float:
    found = re.match(r"\s*-?[\d.]+", value or "")
    try:
        return float(found.group()) if found else 0.0
    except ValueError:
        return 0.0


def _children(node) -> list:
    child, found = node.child, []
    while child is not None:
        found.append(child)
        child = child.next
    return found


def _svg_labels(svg) -> tuple[list[_Label], list[str], bool]:
    """(texts with their positions, texts on shapes, whether the positions can be trusted)."""
    labels, on_shapes, exact = [], [], True
    stack = [(child, 0.0, 0.0, 0) for child in _children(svg)[::-1]]
    while stack:
        node, x, y, group = stack.pop()
        if node.tag.startswith("-") or node.tag in ("defs", "style", "script", "desc"):
            continue
        attrs = node.attributes
        turned = attrs.get("transform") or ""
        shift = SHIFT.search(turned)
        x += _number(shift.group(1)) if shift else 0
        y += _number(shift.group(2)) if shift else 0
        # A turned label still stands at its own point; anything else moves in unknown ways.
        rest = re.sub(r"rotate\([^)]*\)" if node.tag == "text" else r"^$", "", turned)
        exact = exact and not SHIFT.sub("", rest).strip(" ,")
        if node.tag == "text":
            text = " ".join(node.text(separator=" ").split())
            inner = node.css_first("tspan[x]")
            px = attrs.get("x") or (inner.attributes.get("x") if inner is not None else None)
            anchor = attrs.get("text-anchor") or ""
            if text:
                at_y = y + _number(attrs.get("y"))
                labels.append(_Label(text, x + _number(px), at_y, anchor, group))
            continue
        if node.tag == "title" and node.parent.tag not in ("svg", "g"):
            on_shapes.append(" ".join(node.text().split()))
        elif attrs.get("aria-label") and node.tag != "g":
            on_shapes.append(" ".join(attrs["aria-label"].split()))
        group = node.mem_id if node.tag == "g" else group
        stack.extend((child, x, y, group) for child in _children(node)[::-1])
    return labels, [text for text in on_shapes if text], exact


def _pairs_in_groups(labels: list[_Label]) -> list[tuple[str, str]]:
    """Groups that each hold one label and one value."""
    groups: dict[int, list[_Label]] = {}
    for label in labels:
        groups.setdefault(label.group, []).append(label)
    pairs = []
    for members in groups.values():
        values = [m for m in members if is_number(m.text)]
        if len(members) == 2 and len(values) == 1:
            name = next(m for m in members if m is not values[0])
            pairs.append((name.text, values[0].text))
    return pairs


def _pairs_in_line(labels: list[_Label], across: str, along: str) -> list[tuple[str, str]]:
    """Values standing exactly over (or beside) the labels of one axis, one value each."""
    names = [m for m in labels if not is_number(m.text)]
    rows = Counter(round(getattr(m, along)) for m in names)
    if not rows or rows.most_common(1)[0][1] < 2:
        return []
    row = rows.most_common(1)[0][0]
    axis = [m for m in names if round(getattr(m, along)) == row]
    values = [m for m in labels if is_number(m.text)]
    pairs = []
    for name in axis:
        place = getattr(name, across)
        same = [v for v in values if abs(getattr(v, across) - place) <= 1]
        if len(same) > 1 or (same and across == "x" and same[0].anchor != name.anchor):
            return []  # several series, or not lined up the same way
        if same:
            pairs.append((name.text, same[0].text))
    return pairs


def read_svg(svg) -> Chart | None:
    """The chart an <svg> draws, or None for icons and drawings."""
    labels, on_shapes, exact = _svg_labels(svg)
    titles = [n.text() for n in _children(svg) if n.tag in ("title", "desc")]
    about = " ".join(" ".join([svg.attributes.get("aria-label") or "", *titles]).split())
    numbers = sum(is_number(m.text) for m in labels)
    numbers += sum(bool(re.search(r"\d", text)) for text in on_shapes)
    is_chart = CHART_WORDS.search(about) or (numbers >= 2 and len(labels) + len(on_shapes) >= 4)
    if not is_chart or len(svg.css(SHAPES)) < 2:
        return None
    pairs = _pairs_in_groups(labels)
    if len(pairs) < 2:
        pairs = []
        if exact:
            pairs = _pairs_in_line(labels, "x", "y") or _pairs_in_line(labels, "y", "x")
    lines = [f"{name} | {value}" for name, value in pairs] + on_shapes
    used = Counter(text for pair in pairs for text in pair)
    rest = []
    for label in labels:
        if used[label.text]:
            used[label.text] -= 1
        else:
            rest.append(label.text)
    if rest:
        lines.append("Other text in the chart: " + "; ".join(rest))
    if about:
        lines.insert(0, about)
    if not pairs and not on_shapes:
        lines.append(UNPAIRED if numbers else UNREAD)
    return Chart(about[:200], lines)


# --- reading data written in JavaScript ---


class _Unknown:
    """Something only a browser could work out, such as a function call."""


UNKNOWN = _Unknown()
TOKEN = re.compile(
    r"""\s*(?://[^\n]*\n\s*|/\*.*?\*/\s*)*(
    "(?:[^"\\]|\\.)*" | '(?:[^'\\]|\\.)*' | `(?:[^`\\$]|\\.)*`
    | -?(?:\d[\d_]*\.?\d*|\.\d+)(?:[eE][+-]?\d+)? | [\w$]+(?:\.[\w$]+)* | . )""",
    re.X | re.S,
)
ESCAPE = re.compile(r"\\(?:u([0-9a-fA-F]{4})|x([0-9a-fA-F]{2})|(.))", re.S)
MAX_DEPTH = 40
MAX_SCRIPT = 1_000_000
MAX_LOOKUPS = 60


@dataclass(frozen=True)
class _Number:
    text: str  # as written, so that 1.50 stays 1.50


class _Script:
    """Reads object and array literals. Anything else in them becomes UNKNOWN."""

    def __init__(self, text: str):
        self._text = text
        self._at = 0
        self._lookups = 0
        self._names: set[str] = set()  # variables being looked up, against endless loops

    def _read_at(self, position: int):
        saved, self._at = self._at, position
        try:
            return self._value(0)
        finally:
            self._at = saved

    def arguments(self, start: int) -> list:
        """Up to three arguments of a call."""
        self._at = start
        found = []
        try:
            while len(found) < 3:
                found.append(self._value(0))
                if self._peek() != ",":
                    break
                self._next()
        except ValueError:
            pass  # keep what was read before the script became unclear
        return found

    def _next(self) -> str:
        found = TOKEN.match(self._text, self._at)
        if not found:
            raise ValueError("The script ends too early")
        self._at = found.end()
        return found.group(1)

    def _peek(self) -> str:
        at = self._at
        token = self._next()
        self._at = at
        return token

    def _value(self, depth: int):
        if depth > MAX_DEPTH:
            raise ValueError("Nested too deep")
        token = self._next()
        if token == "{":
            value = self._object(depth)
        elif token == "[":
            value = self._array(depth)
        elif token[0] in "\"'`" and len(token) > 1:
            value = ESCAPE.sub(_unescape, token[1:-1])
        elif re.match(r"-?\.?\d", token):
            value = _Number(token)
        elif token == "null":
            value = None
        elif re.match(r"[A-Za-z_$][\w$]*$", token) and token not in ("function", "new", "async"):
            value = self._variable(token)
        else:
            value = UNKNOWN
        if self._at < len(self._text) and self._peek() not in (",", "}", "]", ")", ";", ":"):
            if value is not UNKNOWN and depth == 0:
                return value  # the statement ended without a semicolon
            self._skip()
            return UNKNOWN
        return value

    def _object(self, depth: int) -> dict:
        found = {}
        while (token := self._next()) != "}":
            if token == ",":
                continue
            key = ESCAPE.sub(_unescape, token[1:-1]) if token[0] in "\"'" else token
            if self._peek() == ":":
                self._next()
                found[key] = self._value(depth + 1)
            else:  # shorthand, a method or a spread
                self._skip()
                found[key] = UNKNOWN
        return found

    def _array(self, depth: int) -> list:
        found = []
        while self._peek() != "]":
            found.append(self._value(depth + 1))
            if self._peek() == ",":
                self._next()
            elif self._peek() != "]":
                raise ValueError("Not a list")
        self._next()
        return found

    def _skip(self) -> None:
        """Move to the end of an expression this can't read."""
        open_brackets = 0
        while self._at < len(self._text):
            token = self._peek()
            if not open_brackets and token in (",", "}", "]", ")", ";"):
                return
            open_brackets += (token in ("{", "[", "(")) - (token in ("}", "]", ")"))
            self._next()

    def _variable(self, name: str):
        """The value of a variable that is set exactly once in the script."""
        set_at = re.compile(rf"(?<![\w$.]){re.escape(name)}\s*=(?![=>])")
        places = [m.end() for m in set_at.finditer(self._text)]
        self._lookups += 1
        if self._lookups > MAX_LOOKUPS or name in self._names:
            return UNKNOWN
        if len(places) != 1 or self._is_changed(name):
            return UNKNOWN
        self._names.add(name)
        try:
            return self._read_at(places[0])
        finally:
            self._names.discard(name)

    def _is_changed(self, name: str) -> bool:
        change = (
            r"(?:\.(?:push|unshift|splice|pop|shift|reverse|sort|fill)\s*\("
            r"|(?:\[[^\]]*\]|\.\w+)+\s*[-+*/]?=(?!=))"
        )
        return bool(re.search(rf"(?<![\w$.]){re.escape(name)}\s*{change}", self._text))


def _unescape(match: re.Match) -> str:
    code = match.group(1) or match.group(2)
    if code:
        return chr(int(code, 16))
    return {"n": "\n", "t": "\t", "\n": ""}.get(match.group(3), match.group(3))


# --- finding charts in that data ---

CHART_CALL = re.compile(
    r"new\s+(?:\w+\.)*\w*Chart\s*\(|\bchart\s*\(|\.(?:newPlot|react|setOption|setData)\s*\("
    r"|\b(?:vegaEmbed|embed|arrayToDataTable)\s*\(",
    re.I,
)
MAX_CALLS = 30


def draws_chart(text: str) -> bool:
    return bool(CHART_CALL.search(text))


def read_scripts(text: str) -> list[Chart]:
    """Charts whose data is written in a script or a JSON block."""
    values = []
    if text.lstrip()[:1] in ("{", "["):
        try:
            values = [json.loads(text, parse_int=_Number, parse_float=_Number)]
        except (ValueError, RecursionError):
            return []
    elif len(text) <= MAX_SCRIPT:
        script = _Script(text)
        for call in list(CHART_CALL.finditer(text))[:MAX_CALLS]:
            values.extend(script.arguments(call.end()))
    found: list[Chart] = []
    for value in values:
        for chart in _charts_in(value):
            if chart not in found:
                found.append(chart)
    return found


def _charts_in(value) -> list[Chart]:
    """Look through nested data for the shapes that chart libraries use."""
    found, stack = [], [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            chart = _series_chart(item) or _rows_chart(item)
            if chart:
                found.append(chart)
            else:
                stack.extend(list(item.values())[::-1])
        elif isinstance(item, list) and len(item) <= MAX_POINTS:
            chart = _traces_chart(item) or _grid_chart(item)
            if chart:
                found.append(chart)
            else:
                stack.extend(item[::-1])
    return found


def _text(value) -> str:
    """How a label or value is written, or "" if it isn't a plain one."""
    if isinstance(value, _Number):
        return value.text
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, dict):  # {text: "Sales"} or a point {name, y}
        return _text(value.get("text", value.get("y", value.get("value"))))
    if isinstance(value, list) and all(isinstance(part, str) for part in value):
        return " ".join(value)
    return ""


def _title(data: dict) -> str:
    options = data.get("options") if isinstance(data.get("options"), dict) else {}
    plugins = options.get("plugins") if isinstance(options.get("plugins"), dict) else {}
    layout = data.get("layout") if isinstance(data.get("layout"), dict) else {}
    places = (data.get("title"), plugins.get("title"), options.get("title"), layout.get("title"))
    return next((text for text in map(_text, places) if text), "")


def _first(value):
    return value[0] if isinstance(value, list) and value else value


def _chart(
    title: str, labels: list, series: list[tuple[str, list]], corner: str = ""
) -> Chart | None:
    """A chart as a table. A series is used only if it has one plain value for every label."""
    names = [_text(label) for label in labels]
    if not 0 < len(names) <= MAX_POINTS or not all(names):
        return None
    good, bad = [], []
    for name, values in series:
        fits = isinstance(values, list) and len(values) == len(names)
        plain = fits and all(v is None or isinstance(v, _Number) or _text(v) for v in values)
        (good if plain else bad).append((name, values))
    if not series:
        return None
    lines = [
        " | ".join([name, *(_text(values[i]) for _, values in good)])
        for i, name in enumerate(names)
    ]
    if bad:
        which = ", ".join(name for name, _ in bad if name) or "the data"
        lines.append(f"[The values of {which} can't be read from this page.]")
    header = " | ".join([corner, *(name for name, _ in good)]) if good else ""
    return Chart(title, lines, header if header.strip(" |") else "")


def _series_chart(data: dict) -> Chart | None:
    """Chart.js (labels, datasets), Highcharts and ECharts (series with an axis or names)."""
    inner = data.get("data") if isinstance(data.get("data"), dict) else data
    if isinstance(inner.get("labels"), list) and isinstance(inner.get("datasets"), list):
        sets = [s for s in inner["datasets"] if isinstance(s, dict)]
        series = [(_text(s.get("label")), s.get("data")) for s in sets]
        return _chart(_title(data), inner["labels"], series)
    series = data.get("series")
    series = [series] if isinstance(series, dict) else series
    if not isinstance(series, list) or not all(isinstance(s, dict) for s in series) or not series:
        return None
    named = [(_text(s.get("name")), s.get("data")) for s in series]
    axes = [_first(data.get(key)) for key in ("xAxis", "yAxis")]
    for axis in axes:
        labels = axis.get("categories", axis.get("data")) if isinstance(axis, dict) else None
        if isinstance(labels, list):
            corner = _text(axis.get("title")) or _text(axis.get("name"))
            return _chart(_title(data), labels, named, corner)
    points = series[0].get("data")
    if len(series) == 1 and isinstance(points, list):
        if points and all(isinstance(p, dict) and "name" in p for p in points):
            return _chart(_title(data), [p["name"] for p in points], [(named[0][0], points)])
        if points and all(isinstance(p, list) and len(p) == 2 for p in points):
            values = [p[1] for p in points]
            return _chart(_title(data), [p[0] for p in points], [(named[0][0], values)])
    return None


def _rows_chart(data: dict) -> Chart | None:
    """Vega: {data: {values: [{field: value}]}}."""
    inner = data.get("data")
    rows = inner.get("values") if isinstance(inner, dict) else None
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        return None
    fields = list(rows[0])
    if len(fields) < 2 or any(list(row) != fields for row in rows):
        return None
    series = [(field, [row[field] for row in rows]) for field in fields[1:]]
    return _chart(_title(data), [row[fields[0]] for row in rows], series, fields[0])


def _traces_chart(items: list) -> Chart | None:
    """Plotly: [{x: [...], y: [...]}] or [{labels: [...], values: [...]}]."""
    traces = [t for t in items if isinstance(t, dict)]
    for names, values in (("x", "y"), ("labels", "values")):
        usable = [t for t in traces if isinstance(t.get(names), list) and values in t]
        if not usable or len(usable) != len(items):
            continue
        labels = usable[0][names]
        if usable[0].get("orientation") == "h" or any(t[names] != labels for t in usable):
            if len(usable) > 1 or not isinstance(usable[0][values], list):
                return None
            names, values = values, names
            labels = usable[0][names]
        return _chart("", labels, [(_text(t.get("name")), t[values]) for t in usable])
    return None


def _grid_chart(items: list) -> Chart | None:
    """Google Charts: a header row, then rows of a label and its numbers."""
    if len(items) < 2 or not all(isinstance(row, list) and len(row) > 1 for row in items):
        return None
    header, *rows = items
    if not all(isinstance(name, str) for name in header):
        return None
    if any(len(row) != len(header) for row in rows):
        return None
    if not all(isinstance(value, _Number) or value is None for row in rows for value in row[1:]):
        return None
    series = [(name, [row[i] for row in rows]) for i, name in enumerate(header) if i]
    return _chart("", [row[0] for row in rows], series, header[0])
