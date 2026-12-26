"""Reads one PDF in its own process: python -m engine.pdf_worker LAST_PAGE < file.pdf

Writes one JSON line per page, so whatever was read before a time limit is kept.
pdf.py starts this and can end it at any moment.
"""

from __future__ import annotations

import ctypes
import json
import math
import sys
from dataclasses import asdict
from statistics import median

import pypdfium2 as pdfium
import pypdfium2.raw as c

from engine.pdf_layout import RAISED, Rule, Table, Word, read_page

MEMORY_BYTES = 2_000_000_000
TINY = 3.0  # points
WHITE = 235  # of 255
INVISIBLE = 3  # PDF text render mode


# --- positions ---


class Space:
    """Turns PDF positions into points from the top left of the page as it is shown."""

    def __init__(self, page):
        self._left, self._bottom, right, top = page.get_bbox()
        self._width, self._height = right - self._left, top - self._bottom
        self.turned = page.get_rotation()

    def point(self, x: float, y: float) -> tuple[float, float]:
        x, y = x - self._left, y - self._bottom
        return {
            0: (x, self._height - y),
            90: (y, x),
            180: (self._width - x, y),
            270: (self._height - y, self._width - x),
        }[self.turned]

    def box(self, box) -> tuple[float, float, float, float]:
        """(left, right, top, bottom)"""
        (a, b), (c_, d) = self.point(box.left, box.top), self.point(box.right, box.bottom)
        return min(a, c_), max(a, c_), min(b, d), max(b, d)


# --- letters to words ---


def read_words(page, text_page, space: Space) -> tuple[list[Word], list[str], str]:
    """(visible words, hidden words, text that runs sideways)."""
    raw = text_page.raw
    box = c.FS_RECTF()
    x, y = ctypes.c_double(), ctypes.c_double()
    words: list[Word] = []
    first_letters: list[int] = []
    sideways = ""
    in_word = False
    for i in range(text_page.count_chars()):
        code = c.FPDFText_GetUnicode(raw, i)
        letter = chr(code) if code < 0x110000 else "\ufffd"
        if letter.isspace() or code == 0:
            in_word = False
            sideways += " "
            continue
        if abs(math.sin(c.FPDFText_GetCharAngle(raw, i) - math.radians(space.turned))) > 0.3:
            sideways += letter
            continue
        c.FPDFText_GetLooseCharBox(raw, i, box)
        c.FPDFText_GetCharOrigin(raw, i, x, y)
        left, right, top, bottom = space.box(box)
        size, base = bottom - top, space.point(x.value, y.value)[1]
        if code in (2, 0xFFFE):
            letter = "\u00ad"  # a hyphen at a line end
        elif code < 32:
            letter = "\ufffd"  # the font doesn't say which letter this is
        last = words[-1] if words else None
        if in_word and last and -1.5 * last.size < left - last.x1 < 0.3 * last.size + 1:
            raised = size < 0.85 * last.size and 0.15 < (last.base - base) / last.size < 0.8
            if raised or abs(base - last.base) < 0.35 * last.size:
                last.text += letter.translate(RAISED) if raised else letter
                last.x1 = max(last.x1, right)
                continue
        words.append(Word(letter, left, right, top, bottom, base, size, glued=in_word))
        first_letters.append(i)
        in_word = True
    return *_sort_out_hidden(page, raw, words, first_letters), " ".join(sideways.split())


def _is_bold(raw, index: int) -> bool:
    name = ctypes.create_string_buffer(128)
    c.FPDFText_GetFontInfo(raw, index, name, 128, None)
    lowered = name.value.lower()
    return b"bold" in lowered or b"-bd" in lowered or b"medi" in lowered or b"black" in lowered


def _sort_out_hidden(page, raw, words, first_letters) -> tuple[list[Word], list[str]]:
    width, height = page.get_size()
    scanned = has_page_image(page)
    red, green, blue, alpha = (ctypes.c_uint() for _ in range(4))
    picture = None
    visible, hidden = [], []
    for word, index in zip(words, first_letters):
        c.FPDFText_GetFillColor(raw, index, red, green, blue, alpha)
        mode = c.FPDFTextObj_GetTextRenderMode(c.FPDFText_GetTextObject(raw, index))
        outside = word.x1 < 0 or word.x0 > width or word.bottom < 0 or word.top > height
        # Scans often carry their recognised text invisibly on top of the picture.
        unseen = (mode == INVISIBLE or alpha.value == 0) and not scanned
        gone = outside or unseen or word.size < TINY
        if not gone and mode != INVISIBLE and min(red.value, green.value, blue.value) >= WHITE:
            picture = picture or _Picture(page)
            gone = not picture.shows(word)
        if gone:
            hidden.append(word.text)
        else:
            word.bold = _is_bold(raw, index)
            visible.append(word)
    return visible, hidden


class _Picture:
    """The page as drawn, to tell white text on white from white text on a dark box."""

    def __init__(self, page):
        self._scale = min(2.0, 1500 / max(page.get_size()))
        bitmap = page.render(scale=self._scale, grayscale=True)
        self._stride, self._width, self._height = bitmap.stride, bitmap.width, bitmap.height
        self._bytes = bytes(bitmap.buffer)

    def shows(self, word: Word) -> bool:
        left = max(int(word.x0 * self._scale), 0)
        right = min(int(word.x1 * self._scale) + 1, self._width)
        darkest, lightest = 255, 0
        top, bottom = int(word.top * self._scale), int(word.bottom * self._scale) + 1
        for y in range(max(top, 0), min(bottom, self._height)):
            line = self._bytes[y * self._stride + left : y * self._stride + right]
            if line:
                darkest, lightest = min(darkest, min(line)), max(lightest, max(line))
        return lightest - darkest > 40


# --- lines and pictures ---


def has_page_image(page) -> bool:
    width, height = page.get_size()
    for item in page.get_objects(filter=[c.FPDF_PAGEOBJ_IMAGE], max_depth=2):
        left, bottom, right, top = item.get_bounds()
        if (right - left) * (top - bottom) > 0.5 * width * height:
            return True
    return False


def read_rules(page, space: Space) -> list[Rule]:
    """Straight horizontal and vertical lines, including the edges of filled boxes."""
    rules = []
    x, y = ctypes.c_float(), ctypes.c_float()
    for item in page.get_objects(filter=[c.FPDF_PAGEOBJ_PATH], max_depth=1):
        matrix = item.get_matrix()
        points = []
        for i in range(min(c.FPDFPath_CountSegments(item.raw), 2000)):
            segment = c.FPDFPath_GetPathSegment(item.raw, i)
            c.FPDFPathSegment_GetPoint(segment, x, y)
            point = space.point(*matrix.on_point(x.value, y.value))
            if c.FPDFPathSegment_GetType(segment) == c.FPDF_SEGMENT_MOVETO:
                start = point
            elif points and c.FPDFPathSegment_GetType(segment) == c.FPDF_SEGMENT_LINETO:
                rules.extend(_rule(points[-1], point))
            points.append(point)
            if c.FPDFPathSegment_GetClose(segment):
                rules.extend(_rule(point, start))
    return rules


def _rule(a, b) -> list[Rule]:
    x0, x1 = sorted((a[0], b[0]))
    top, bottom = sorted((a[1], b[1]))
    if bottom - top < 1 and x1 - x0 > 5:
        return [Rule(x0, x1, top, top)]
    if x1 - x0 < 1 and bottom - top > 5:
        return [Rule(x0, x0, top, bottom)]
    return []


# --- pages ---


def read(page, before: Table | None) -> tuple[dict, Table | None]:
    """One page, and its last table in case the next page continues it."""
    space = Space(page)
    words, hidden, sideways = read_words(page, page.get_textpage(), space)
    lines, tables, failed = read_page(words, read_rules(page, space), before)
    return {
        "height": page.get_height(),
        "lines": [
            {
                "column": column,
                "text": line.text,
                "x0": line.x0,
                "x1": line.x1,
                "top": line.top,
                "bottom": line.bottom,
                "size": round(median(w.size for w in line.words), 1),
                "bold": all(w.bold for w in line.words),
            }
            for column, line in lines
        ],
        "tables": [asdict(table) for table in tables],
        "failed_tables": failed,
        "hidden": " ".join(hidden),
        "sideways": sideways,
        "scanned": not words and has_page_image(page),
    }, (tables[-1] if tables else None)


def write(item: dict) -> None:
    sys.stdout.write(json.dumps(item) + "\n")
    sys.stdout.flush()


def limit_memory() -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    except (ImportError, ValueError, OSError):
        pass  # Windows and macOS can't; the time and size limits still hold


def main() -> None:
    limit_memory()
    last = int(sys.argv[1])
    try:
        document = pdfium.PdfDocument(sys.stdin.buffer.read())
    except pdfium.PdfiumError as exc:
        write({"error": "password" if "assword" in str(exc) else "damaged"})
        return
    write({"pages": len(document), "info": document.get_metadata_dict()})
    table = None
    for index in range(min(last or len(document), len(document))):
        try:
            result, table = read(document[index], table)
            write(result)
        except (pdfium.PdfiumError, MemoryError, ValueError):
            write({"unreadable": True})
    write({"done": True})


if __name__ == "__main__":
    main()
