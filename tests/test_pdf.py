import os
import re
import subprocess
import threading
import time

import pypdfium2 as pdfium
import pytest

from engine import pdf, safety, server
from engine.models import EngineError, FetchedPage, Hit
from engine.pdf import read_pdf
from tests.conftest import PAGES, FakeProvider
from tests.pdf_maker import PICTURE, box, grid, line, lines_of, make_pdf, text

LEFT = [f"Left line {i} tells how the harbour was built" for i in range(12)]
RIGHT = [f"Right line {i} lists what the ferry carries" for i in range(12)]


def read(data, seconds=15.0, slice_id="", **page):
    if not isinstance(data, bytes):
        data = (PAGES / data).read_bytes()
    found = FetchedPage("https://site.test/a.pdf", 200, "application/pdf", "", raw=data, **page)
    return read_pdf(found, time.monotonic() + seconds, slice_id)


def tables(doc):
    return [item for item in doc.slices if item.kind == "table"]


def value(doc, row, column):
    """The one value under `column` in the row starting with `row`, in any table."""
    found = set()
    for item in tables(doc):
        header, *rows = (part.split(" | ") for part in item.text.splitlines())
        for cells in rows:
            if " | ".join(cells).startswith(row) and column in header:
                found.add(cells[header.index(column)])
    assert len(found) == 1, found
    return found.pop()


def all_text(doc):
    return "\n".join(item.text for item in doc.slices)


def no_child_left():
    try:
        os.waitpid(-1, os.WNOHANG)
        return False
    except ChildProcessError:
        return True


# --- exact numbers ---


def test_real_tax_table_keeps_each_value_with_its_row_and_column():
    doc = read("tax_table.pdf")
    columns = {
        "Single": "2,791",
        "And you are— Married filing jointly * Your tax is—": "2,543",
        "And you are— Married filing separately Your tax is—": "2,791",
        "Head of a household": "2,685",
    }
    for column, amount in columns.items():
        assert value(doc, "25,300 | 25,350", column) == amount
    assert value(doc, "29,000 | 29,050", "Head of a household") == "3,129"
    assert not doc.notes


def test_real_standard_with_two_header_rows():
    doc = read("aes_rounds.pdf")
    assert value(doc, "AES-128", "Number of rounds Nr") == "10"
    assert value(doc, "AES-192", "Key length (in bits)") == "192"
    assert value(doc, "AES-256", "Number of rounds Nr") == "14"
    assert value(doc, "AES-256", "Key length Nk") == "8"


def test_price_table_with_lines_and_an_empty_cell():
    rows = [["Plan", "Monthly", "Yearly"], ["Basic", "$4.50", ""], ["Pro", "$19.00", "$190.00"]]
    doc = read(make_pdf(grid(60, 100, rows)))
    assert tables(doc)[0].text.splitlines() == [
        "Plan | Monthly | Yearly", "Basic | $4.50 | ", "Pro | $19.00 | $190.00",
    ]  # fmt: skip


def test_table_without_lines_is_read_by_its_columns():
    marks = [text(x, 100, w) for x, w in ((60, "Route"), (200, "Adult"), (300, "Child"))]
    fares = (("Harbour", "4.50", "2.25"), ("Island", "12.00", "6.00"), ("Coast", "8.75", "4.40"))
    for i, row in enumerate(fares):
        marks += [text(x, 114 + 14 * i, w) for x, w in zip((60, 200, 300), row)]
    doc = read(make_pdf(marks))
    assert value(doc, "Island", "Child") == "6.00"
    assert value(doc, "Coast", "Adult") == "8.75"


def test_table_on_the_next_page_takes_over_the_header():
    first = [["Item", "Price"]] + [[f"Part {i}", f"{i}.50"] for i in range(5)]
    second = [[f"Part {i}", f"{i}.50"] for i in range(5, 9)]
    doc = read(make_pdf(grid(60, 600, first), grid(60, 60, second)))
    assert value(doc, "Part 7", "Price") == "7.50"
    assert tables(doc)[1].title.endswith("(page 2)")


def test_unclear_table_stays_plain_text_and_says_so():
    marks = [line(60, y, 400, y) for y in (90, 106, 190)]
    marks += [text(60, 102, "Model"), text(200, 102, "Speed"), text(300, 102, "Cost")]
    marks += [text(60, 120, "One"), text(200, 120, "5"), text(300, 120, "7")]
    marks += [text(60, 140, "Two"), text(240, 140, "between 81 and 95 both"), text(200, 160, "6")]
    marks += [text(300, 160, "9")]
    doc = read(make_pdf(marks))
    assert not tables(doc)
    assert "between 81 and 95 both" in all_text(doc)
    assert "page 1" in doc.notes[0] and "reliably" in doc.notes[0]


# --- reading order and wording ---


def test_two_columns_are_read_one_at_a_time():
    marks = [text(150, 60, "The harbour and its ferry", size=18)]
    doc = read(make_pdf(marks + lines_of(LEFT, 60, 100) + lines_of(RIGHT, 320, 100)))
    words = all_text(doc)
    assert " ".join(LEFT) in words and " ".join(RIGHT) in words
    assert words.index(LEFT[-1]) < words.index(RIGHT[0])
    assert doc.title == "The harbour and its ferry"


def test_page_numbers_headings_and_repeated_headers():
    def page(number, words):
        body = lines_of(["The rule applies to every ferry on the bay."] * 6, 60, 160)
        head = [text(60, 40, f"Harbour Rules {number}"), text(300, 760, str(number))]
        return [*head, text(60, 130, words, size=16), *body]

    doc = read(make_pdf(*(page(i, f"Chapter {i}") for i in range(1, 5)), title="Harbour rules"))
    last = doc.slices[-1]
    assert last.title == "Chapter 4 (page 4)"
    assert last.content.startswith("Harbour rules > Chapter 4 > page 4\n\nThe rule applies")
    assert "Harbour Rules 4" in doc.hidden_text and "Harbour Rules 4" not in all_text(doc)
    assert doc.date == "2026-01-05"


def test_sentence_over_two_pages_stays_whole():
    first = lines_of(["Fares rise on the first of May, and"], 60, 700)
    doc = read(make_pdf(first, lines_of(["children still travel free."], 60, 100)))
    whole = doc.slices[0]
    assert whole.text == "Fares rise on the first of May, and children still travel free."
    assert whole.title.endswith("(pages 1–2)")


def test_landscape_page_is_read_upright():
    upright = f"0 1 -1 0 612 0 cm 1 0 0 1 0 {-180} cm"  # turn the drawing to match /Rotate
    doc = read(make_pdf([upright, *lines_of(["First line here.", "Second line here."], 60, 100)], turned=90))
    assert "First line here. Second line here." in " ".join(all_text(doc).split())


def test_page_with_only_the_title_keeps_its_text():
    for doc in (
        read(make_pdf([text(60, 100, "Dummy PDF file", size=16, bold=True)])),
        read(make_pdf([text(60, 100, "Dummy PDF file", size=16, bold=True)], title="Dummy PDF file")),
    ):
        assert [item.text for item in doc.slices] == ["Dummy PDF file"]
        assert doc.slices[0].title == "Dummy PDF file (page 1)"


def test_title_page_is_not_lost_before_other_pages():
    cover = [text(60, 300, "Harbour report", size=24)]
    body = ["Trips rose to 350 in May.", "They fell to 290 in June, after the storm."]
    doc = read(make_pdf(cover, lines_of(body, 60, 100)))
    assert doc.slices[0].text == "Harbour report" and "290 in June" in doc.slices[1].text


def test_short_number_is_only_a_page_number_in_the_margin():
    marks = [text(60, 300, "Ferries counted in May"), text(60, 340, "350"), text(300, 770, "7")]
    doc = read(make_pdf(marks))
    assert "350" in all_text(doc) and "7" in doc.hidden_text.splitlines()


def test_no_word_of_a_real_file_is_lost():
    for name in ("tax_table.pdf", "aes_rounds.pdf"):
        with pdfium.PdfDocument(PAGES / name) as file:
            words = {w for page in file for w in page.get_textpage().get_text_range().split()}
        doc = read(name)
        kept = "".join(f"{item.content} {doc.hidden_text}" for item in doc.slices)
        kept = "".join(kept.split())
        lost = [w for w in words if re.fullmatch(r"[A-Za-z]{4,}|[\d,]{3,}", w) and w not in kept]
        assert not lost


def test_empty_pdf_is_not_said_to_need_a_browser():
    doc, warnings = safety.clean(read(make_pdf([])))
    assert not doc.slices
    assert [w.code for w in warnings] == ["partial"] and "browser" not in warnings[0].detail


# --- hidden text ---


def test_hidden_text_is_kept_out_of_slices():
    doc = read(
        make_pdf(
            [
                text(60, 100, "Open every day."),
                text(60, 130, "whitewords", color="1 1 1"),
                text(60, 150, "tinywords", size=1),
                text(900, 170, "offpagewords"),
                text(60, 190, "unseenwords", mode=3),
                box(50, 280, 300, 310, color="0 0 0.5"),
                text(60, 300, "White on a dark box is fine", color="1 1 1"),
            ]
        )
    )
    for word in ("whitewords", "tinywords", "offpagewords", "unseenwords"):
        assert word in doc.hidden_text and word not in all_text(doc)
    assert "White on a dark box is fine" in all_text(doc)


# --- files that can't be read ---


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"%PDF-1.7", "damaged"),
        (b"not a pdf at all", "damaged"),
        (b"", "damaged"),
        (make_pdf([PICTURE], [PICTURE]), "scan"),
        (make_pdf([text(60, 100, "Secret")], encrypt=True), "password"),
    ],
)
def test_unreadable_files_give_a_clear_error(data, reason):
    with pytest.raises(EngineError, match=reason) as caught:
        read(data)
    assert caught.value.code == "unsupported"


def test_file_over_the_size_limit_says_so():
    data = (PAGES / "aes_rounds.pdf").read_bytes()[:20_000]
    with pytest.raises(EngineError, match="size limit"):
        read(data, truncated=True)


def test_partly_scanned_file_names_the_pages():
    doc = read(make_pdf([text(60, 100, "Readable page.")], [PICTURE]))
    assert "Readable page." in all_text(doc)
    assert "picture" in doc.notes[0] and "2" in doc.notes[0]


# --- time limits and IDs ---


@pytest.fixture(scope="module")
def huge():
    return make_pdf(*(lines_of([f"Page {n} line {i} of the log." for i in range(50)], 60, 60)
                      for n in range(3000)))  # fmt: skip


def test_huge_file_stops_in_time_and_keeps_its_ids(huge):
    started = time.monotonic()
    short, longer = read(huge, 1.5), read(huge, 3)
    assert time.monotonic() - started < 5.5
    assert no_child_left()
    assert not short.complete and "pages were read in time" in short.notes[0]
    shared = min(len(short.slices), len(longer.slices))
    assert shared > 5 and short.slices[:shared] == longer.slices[:shared]


def test_open_reads_only_as_far_as_the_slice(huge):
    wanted = read(huge, 1.5).slices[-1]
    assert wanted in read(huge, 5, wanted.slice_id).slices


def test_every_slice_can_be_opened_alone():
    for name in ("tax_table.pdf", "aes_rounds.pdf"):
        doc = read(name)
        assert len({item.slice_id for item in doc.slices}) == len(doc.slices)
        for item in (doc.slices[0], doc.slices[len(doc.slices) // 2], doc.slices[-1]):
            assert item in read(name, slice_id=item.slice_id).slices


def test_no_time_left_is_a_timeout():
    with pytest.raises(TimeoutError):
        read("aes_rounds.pdf", seconds=0.02)
    assert no_child_left()


def test_at_most_two_processes_run_at_once(monkeypatch):
    running, most, lock = 0, 0, threading.Lock()
    run = subprocess.run

    def counted(*args, **kwargs):
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        try:
            return run(*args, **kwargs)
        finally:
            with lock:
                running -= 1

    monkeypatch.setattr(pdf.subprocess, "run", counted)
    threads = [threading.Thread(target=read, args=("aes_rounds.pdf",)) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert most == 2


# --- through the server ---


def test_inspect_and_open_a_pdf(call, site):
    url = site.url + "/tax_table.pdf"
    listed = call("/inspect", url=url, query="taxable income 25,300 head of household").json()
    assert all("(page" in item["title"] for item in listed["outline"])
    ids = [item["slice_id"] for item in listed["outline"] if item["kind"] == "table"]
    opened = [call("/open", url=url, slice_id=i).json()["content"] for i in ids]
    assert any("25,300 | 25,350 | 2,791 | 2,543 | 2,791 | 2,685" in text for text in opened)


def test_a_result_cut_short_is_not_kept(make_client, site, monkeypatch):
    url, times = site.url + "/aes_rounds.pdf", []
    real = server.read_pdf

    def cut_first(page, deadline, slice_id):
        times.append(deadline - time.monotonic())
        doc = real(page, deadline, slice_id)
        return server.Document(url, 200, "Cut", None, (), complete=False) if len(times) == 1 else doc

    monkeypatch.setattr(server, "read_pdf", cut_first)
    monkeypatch.setattr(server.rerank, "SECONDS", 30)  # a busy computer must not change the order
    call = make_client(FakeProvider([Hit(url, "Standard")]))
    assert call("/find", query="aes rounds", role=None, freshness=None).status_code == 200
    first = call("/inspect", url=url, query="rounds").json()["outline"]
    assert first and call("/inspect", url=url, query="rounds").json()["outline"] == first
    assert len(times) == 2  # read again after the cut result, then kept
    assert times[0] < 5 < times[1]


def test_pdf_text_goes_through_the_safety_check(call, site, monkeypatch):
    seen = []

    def clean(doc):
        seen.append(doc)
        return doc, [server.Warning("injection", "Found one.")]

    monkeypatch.setattr(server.safety, "clean", clean)
    reply = call("/inspect", url=site.url + "/aes_rounds.pdf", query="rounds").json()
    assert seen[0].slices and "injection" in [w["code"] for w in reply["warnings"]]


def test_broken_pdf_does_not_hurt_the_server(call, site):
    reply = call("/inspect", url=site.url + "/pdf", query="x")
    assert (reply.status_code, reply.json()["error"]["code"]) == (400, "unsupported")
    assert call("/inspect", url=site.url + "/ferry.html", query="x").status_code == 200
