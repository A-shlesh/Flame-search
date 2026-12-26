"""Builds small PDFs for tests: text at given places, lines, boxes and a page-size picture."""

WIDTH, HEIGHT = 612, 792


def text(x, y, words, size=10, bold=False, color="0 0 0", mode=0):
    """Words starting at x, standing y points below the top of the page."""
    words = words.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
    font = "F2" if bold else "F1"
    return f"BT /{font} {size} Tf {color} rg {mode} Tr {x} {HEIGHT - y} Td ({words}) Tj ET"


def line(x0, y0, x1, y1):
    return f"0.5 w {x0} {HEIGHT - y0} m {x1} {HEIGHT - y1} l S"


def box(x0, y0, x1, y1, color="0 0 0"):
    return f"{color} rg {x0} {HEIGHT - y1} {x1 - x0} {y1 - y0} re f"


PICTURE = f"q {WIDTH} 0 0 {HEIGHT} 0 0 cm /Im Do Q"


def lines_of(words, x, y, step=12, **style):
    """Several lines of text below each other."""
    return [text(x, y + i * step, item, **style) for i, item in enumerate(words)]


def grid(x, y, rows, width=90, height=20):
    """A table with a line around every cell."""
    right, bottom = x + width * len(rows[0]), y + height * len(rows)
    marks = [line(x, y + i * height, right, y + i * height) for i in range(len(rows) + 1)]
    marks += [line(x + i * width, y, x + i * width, bottom) for i in range(len(rows[0]) + 1)]
    for i, row in enumerate(rows):
        marks += [text(x + 4 + j * width, y + 14 + i * height, c) for j, c in enumerate(row) if c]
    return marks


def make_pdf(*pages, title="", encrypt=False, turned=0):
    """A PDF with one page for each list of marks."""
    fonts = "/F1 3 0 R /F2 4 0 R"
    count = len(pages)
    kids = " ".join(f"{6 + 2 * i} 0 R" for i in range(count))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
        "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray"
        " /BitsPerComponent 8 /Length 1 >>\nstream\n@\nendstream",
    ]
    for i, marks in enumerate(pages):
        content = "\n".join(marks)
        size = len(content.encode("cp1252"))
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {WIDTH} {HEIGHT}] /Rotate {turned}"
            f" /Resources << /Font << {fonts} >> /XObject << /Im 5 0 R >> >>"
            f" /Contents {7 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {size} >>\nstream\n{content}\nendstream")
    objects.append(f"<< /Title ({title}) /CreationDate (D:20260105090000Z) >>")
    trailer = f"/Size {len(objects) + 1} /Root 1 0 R /Info {len(objects)} 0 R"
    if encrypt:
        lock = f"/O <{'41' * 32}> /U <{'42' * 32}>"
        trailer += f" /Encrypt << /Filter /Standard /V 1 /R 2 {lock} /P -4 >> /ID [<00> <00>]"
    data, places = bytearray(b"%PDF-1.7\n"), []
    for number, item in enumerate(objects, 1):
        places.append(len(data))
        data += f"{number} 0 obj\n{item}\nendobj\n".encode("cp1252")
    table = "".join(f"{place:010} 00000 n \n" for place in places)
    end = f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}"
    end += f"trailer\n<< {trailer} >>\nstartxref\n{len(data)}\n%%EOF"
    return bytes(data) + end.encode()
