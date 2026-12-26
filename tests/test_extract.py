from engine.extract import MAX_SLICE_CHARS, count_tokens, extract, parse_date
from engine.models import FetchedPage
from tests.conftest import PAGES


def html(body, url="https://site.test/page"):
    return extract(FetchedPage(url, 200, "text/html", body))


def ferry():
    return html((PAGES / "ferry.html").read_text())


def test_sections_keep_exact_wording_under_their_heading_path():
    doc = ferry()
    assert doc.title == "Harbour ferry | Example Lines"
    assert doc.slices[0].content == (
        "Harbour ferry\n\nThe ferry crosses the bay every day. It’s run by Example Lines."
    )
    fares = next(s for s in doc.slices if s.title == "Fares")
    assert fares.path == ("Harbour ferry", "Fares")
    assert fares.content == (
        "Harbour ferry > Fares\n\nAn adult single costs £4.50.\nChildren under 5 travel free."
    )


def test_table_is_its_own_slice_with_spans_filled_in():
    table = next(s for s in ferry().slices if s.kind == "table")
    assert table.title == "Weekend departures"
    assert table.path == ("Harbour ferry", "Timetable", "Weekend departures")
    assert table.text.splitlines() == [
        "Day | First | Last",
        "Saturday | 09:00 | 18:00",
        "Saturday | 09:30 | 18:30",
        "Sunday | No service | No service",
    ]


def test_scripts_navigation_and_hidden_text_are_left_out():
    doc = ferry()
    text = " ".join(s.content for s in doc.slices)
    for absent in ("script text", "Navigation link", "Hidden words", "color:red"):
        assert absent not in text
    assert doc.hidden_text == "Hidden words for machines."


def test_footer_is_not_filed_under_the_last_heading():
    footer = next(s for s in ferry().slices if "registered" in s.text)
    assert footer.path == ("Harbour ferry | Example Lines",)


def test_ids_are_unique_stable_and_survive_edits_elsewhere():
    source = (PAGES / "ferry.html").read_text()
    first = [s.slice_id for s in html(source).slices]
    assert len(set(first)) == len(first)
    assert first == [s.slice_id for s in html(source).slices]
    edited = html(source.replace("£4.50", "£9").replace("<h2>Fares", "<h2>New</h2><p>n</p><h2>Fares"))
    assert set(first) <= {s.slice_id for s in edited.slices}


def test_long_text_is_split_without_losing_words():
    words = " ".join(f"word{i}." for i in range(5000))
    doc = html(f"<h1>Big</h1><p>{words}</p>")
    assert len(doc.slices) > 5
    assert all(len(s.text) <= MAX_SLICE_CHARS for s in doc.slices)
    assert " ".join(s.text for s in doc.slices) == words


def test_split_table_repeats_its_header():
    rows = "".join(f"<tr><td>{i}</td><td>{'v' * 50}</td></tr>" for i in range(300))
    doc = html(f"<table><tr><th>No</th><th>Value</th></tr>{rows}</table>")
    assert len(doc.slices) > 2
    assert all(s.text.startswith("No | Value\n") for s in doc.slices)


def test_layout_table_is_read_as_text():
    doc = html("<table><tr><td><h2>Inside</h2><p>Words</p></td><td>x</td></tr><tr><td>y</td></tr></table>")
    assert {s.kind for s in doc.slices} == {"section"}
    assert "Words" in " ".join(s.text for s in doc.slices)


def test_broken_html_still_gives_its_text():
    text = " ".join(s.text for s in html((PAGES / "broken.html").read_text()).slices)
    assert "Text one" in text and "Text two" in text


def test_dates():
    assert ferry().date == "2026-03-04"  # modified wins over published
    assert html((PAGES / "old.html").read_text()).date == "2019-03-05"
    assert html("<p>No date.</p>").date is None
    assert html('<script type="application/ld+json">{"datePublished": "2024-02-03"}</script>').date == (
        "2024-02-03"
    )
    assert parse_date("December 1st, 2026") == "2026-12-01"
    for bad in ("03/04/2026", "2026-13-40", "31 February 2026", "soon", "", None):
        assert parse_date(bad) is None


def test_token_estimate():
    assert [count_tokens(t) for t in ("", "abc", "a" * 400)] == [0, 1, 100]
