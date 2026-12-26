"""Short pages, tiny sections and site headers, and the order the first section comes in."""

import asyncio
import time

import pytest

from engine import rerank
from engine.extract import extract
from engine.models import EngineError, FetchedPage, Hit, Slice
from engine.search import search_for_role
from engine.sections import tidy

LONG = "The harbour office keeps a record of every crossing and its weather. " * 12


def page(body):
    return tidy(extract(FetchedPage("https://site.test/page", 200, "text/html", body)))


def texts(doc):
    return [item.text for item in doc.slices]


# --- joining ---


def test_short_page_is_one_section_with_its_table():
    table = "<table><tr><th>Day</th><th>Fare</th></tr><tr><td>Sunday</td><td>4</td></tr></table>"
    doc = page(f"<h1>Ferry</h1><p>It sails daily.</p><h2>Fares</h2>{table}<h2>Dogs</h2><p>Free.</p>")
    assert texts(doc) == ["It sails daily.\nFares\nDay | Fare\nSunday | 4\nDogs\nFree."]
    assert (doc.slices[0].kind, doc.slices[0].title) == ("section", "Ferry")


def test_tiny_neighbours_are_joined_and_long_sections_are_not():
    long = f"<h2>History</h2><p>{LONG}</p><h2>Weather</h2><p>{LONG}</p><h2>Storms</h2><p>{LONG}</p>"
    doc = page(f"<h1>Port</h1>{long}<h2>Phone</h2><p>Call 555.</p><h2>Post</h2><p>Box 7.</p>")
    assert [item.title for item in doc.slices] == ["History", "Weather", "Storms, Phone, Post"]
    assert doc.slices[-1].text.endswith("\nPhone\nCall 555.\nPost\nBox 7.")


def test_tables_of_a_longer_page_stay_apart():
    table = "<table><tr><th>Day</th><th>Fare</th></tr><tr><td>Sunday</td><td>4</td></tr></table>"
    doc = page(f"<h1>Port</h1><p>{LONG * 4}</p><h2>Fares</h2><p>In pounds.</p>{table}")
    assert next(item for item in doc.slices if item.kind == "table").text.startswith("Day | Fare")


def test_long_headings_count_as_text():
    body = "".join(f"<h2>{'Harbour ' * 25}{i}</h2><p>Text {i}.</p>" for i in range(200))
    assert len(page(body).slices) > 20


# --- site headers ---


@pytest.mark.parametrize("tag", ["header", "div"])
def test_site_header_is_hidden_and_the_article_comes_first(tag):
    header = f"<{tag}><a href='/'>Shop</a> <a href='/in'>Sign in</a></{tag}>"
    body = f"{header}<main><h1>Kettle</h1><p>{LONG}</p></main><p>Shop</p>"
    doc = page(body)
    assert [item.title for item in doc.slices] == ["Kettle"]
    assert "Shop" in doc.hidden_text and "Sign in" in doc.hidden_text


def test_notices_and_sentences_around_the_article_stay():
    around = "<div>Sign in to view replies</div><div>This page is archived.</div>"
    doc = page(f"{around}<main><h1>Kettle</h1><p>{LONG}</p></main>")
    everything = "\n".join(texts(doc))
    assert "Sign in to view replies" in everything and "archived" in everything


def test_text_outside_the_article_is_never_joined_into_it():
    around = "<div>Our autumn offers end on Sunday night at the main shop.</div>"
    doc = page(f"{around}<main><h1>Kettle</h1><p>Boil water first. {LONG}</p></main>")
    article = next(item for item in doc.slices if "Boil water" in item.text)
    assert "autumn offers" not in article.text and article.title == "Kettle"


def test_a_page_of_only_loose_words_keeps_them():
    assert "Shop" in "\n".join(texts(page("<div>Shop</div><div>Sign in</div>")))


# --- what comes first ---


def section(name, title, text, top="Smith v. Harbour Board"):
    return Slice(name, "section", title, (top, title), text)


OPINION = [
    section("cite", "Smith v. Harbour Board", "Smith v. Harbour Board, 536 F.3d 853 (8th Cir. 2008)"),
    section("refs", "References", "Smith v. Harbour Board, 536 F.3d 853. Pilots and licence law, 12 L. Rev."),
    section("masthead", "Court", "Smith v. Harbour Board was argued in March before three judges."),
    section("holding", "Opinion", "We hold that a pilot may not steer the vessel without a licence."),
]
CASE = "Smith v. Harbour Board, 536 F.3d 853 (8th Cir. 2008) may a pilot steer without a licence"


@pytest.fixture(params=["model", "no model"])
def reader(request, monkeypatch):
    if request.param == "no model":
        monkeypatch.setattr(rerank, "model", lambda: None)
    elif rerank.model() is None:
        pytest.skip("the model is not on this computer")


def test_the_holding_comes_before_titles_citations_and_references(reader):
    ranked = [item.slice_id for item in rerank.order_slices(OPINION, CASE)]
    assert ranked[0] == "holding" and set(ranked[-2:]) == {"cite", "refs"}


def test_a_short_answer_with_a_number_is_not_held_back(reader):
    born = section("born", "Early life", "Born in 1806.", top="John Roebling")
    title = section("title", "John Roebling", "John Roebling", top="John Roebling")
    assert rerank.order_slices([title, born], "birth year of John Roebling")[0] is born


def test_matching_table_row_stays_first(reader):
    rows = "\n".join(f"Item {i} | {i} | {i}" for i in range(50))
    sheet = Slice("t", "table", "Balance Sheets", ("Report", "Balance Sheets"),
                  f" | May 31, 2021\n{rows}\nTotal assets | 377")
    prose = section("p", "Assets", "Our total assets grew in 2021, as we bought ports.", "Report")
    assert rerank.order_slices([prose, sheet], "total assets May 31, 2021")[0] is sheet


# --- the model ---


def test_model_that_fails_or_is_slow_leaves_the_usual_order(monkeypatch):
    class Broken:
        def score(self, *_):
            raise RuntimeError

    monkeypatch.setattr(rerank, "model", lambda: None)
    usual = rerank.order_slices(OPINION, CASE)
    monkeypatch.setattr(rerank, "model", Broken)
    assert rerank.order_slices(OPINION, CASE) == usual
    if rerank._load():
        monkeypatch.setattr(rerank, "model", rerank._load)
        monkeypatch.setattr(rerank, "SECONDS", 0)
        assert rerank.order_slices(OPINION, CASE) == usual


def test_missing_model_file_turns_the_reranker_off(monkeypatch, tmp_path):
    monkeypatch.setattr(rerank, "FOLDER", tmp_path)
    rerank._load.cache_clear()
    try:
        assert rerank.model() is None and rerank.order_slices(OPINION, CASE)
    finally:
        rerank._load.cache_clear()


def test_words_are_split_like_the_model_expects(tmp_path):
    words = ["[UNK]", "[CLS]", "[SEP]", "cafe", "un", "##known", "$", "5", "日", "本"]
    (tmp_path / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    vocabulary = rerank._Vocabulary(tmp_path / "vocab.txt")
    assert vocabulary.encode("Café un\u00adknown $5 日本 zzz", 99) == [3, 4, 5, 6, 7, 8, 9, 0]
    assert vocabulary.encode("cafe cafe cafe", 2) == [3, 3]


# --- searching again ---


def search(answers, role=None):
    """Run a search whose tries give `answers` in turn. An exception is raised, "slow" hangs."""
    asked = []

    async def lookup(query):
        asked.append(query)
        answer = answers[min(len(asked), len(answers)) - 1]
        if answer == "slow":
            await asyncio.sleep(9)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return asyncio.run(search_for_role(lookup, "ferry", role, timeout=0.1)), asked


HITS = [Hit("https://a.test/", "Ferry")]


@pytest.mark.parametrize("first", ["slow", EngineError("internal", "Busy.")])
def test_failed_search_is_tried_once_more(first):
    assert search([first, HITS]) == (HITS, ["ferry", "ferry"])


def test_refused_search_is_not_repeated():
    with pytest.raises(EngineError):
        search([EngineError("blocked", "No."), HITS])


def test_other_variants_are_used_when_one_times_out():
    hits, asked = search(["slow", HITS, HITS], role="engineer")
    assert hits == HITS and len(asked) == 3


def test_search_that_keeps_failing_gives_the_error_in_time():
    started = time.monotonic()
    with pytest.raises(EngineError):
        search(["slow"])
    assert time.monotonic() - started < 1
