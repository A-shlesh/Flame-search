"""The order of search results: the search's own, changed only for a stated reason. No internet, no model."""

import asyncio

import httpx
import pytest

from engine import rerank
from engine.match import bm25, tokenize
from engine.models import Candidate, Document, Hit, QueryContext, Slice
from engine.owners import Owners, claims, is_government, site
from engine.rank import rank_candidates, rank_hits, trust


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    monkeypatch.setattr(rerank, "model", lambda: None)


def page(url, text, title="Page", status=200):
    return Document(url, status, title, None, (Slice("s-1", "section", title, (title,), text),))


def ranked(query, *pages, role=None, problems={}):
    """(url, title, text) of each page, in the search's order -> the results."""
    found = [
        Candidate(Hit(url, title, text[:300]), None if url in problems else page(url, text, title), (), problems.get(url, ""))
        for url, title, text in pages
    ]
    return asyncio.run(rank_candidates(found, QueryContext(query, role)))


def urls(results):
    return [item.hit.url for item in results]


TEXT = "The Dorn ferry crosses the river {} times a day, and the last one leaves the north pier at nine in the evening on every day of the year."
A, B, C = ((f"https://{name}.test/ferry", "Dorn ferry", TEXT.format(name)) for name in "abc")


# --- order ---


def test_equal_pages_keep_the_order_of_the_search():
    assert [item.hit.url for item in rank_hits([Hit(*p) for p in (B, A, C)], QueryContext("Dorn ferry"))] == [p[0] for p in (B, A, C)]


@pytest.mark.parametrize("worse", [
    ("https://www.facebook.com/dorn", "Dorn ferry", TEXT.format("two")),
    ("https://list.test/", "Top 10 Dorn ferry trips", TEXT.format("two") + " We earn a commission on links."),
    ("https://old.test/", "Dorn ferry (archived)", TEXT.format("two")),
    ("https://fr.test/", "Dorn ferry", "Le bac de Dorn est une des lignes les plus anciennes, et il part dans la nuit. " * 9),
])
def test_a_reason_moves_a_page_down(worse):
    results = ranked("Dorn ferry", worse, A)
    assert urls(results)[0] == A[0]


def test_the_asked_version_and_year_come_first_whatever_the_product():
    for asked, other in (("Fern 3.11", "Fern 3.9"), ("Loomis report 2024", "Loomis report 2025"),
                         ("Fernphone 15", "Fernphone 14"), ("Zone R-3", "Zone R-1")):
        results = ranked(f"{asked} changes", ("https://x.test/1", other, "Changes in it."), ("https://x.test/2", asked, "Changes in it."))
        assert urls(results)[0] == "https://x.test/2"


def test_a_job_moves_the_page_it_needs_up_and_says_why():
    plain = ("https://sky.test/about", "Skyvault", "Skyvault stores files.")
    price = ("https://sky.test/plans", "Skyvault pricing", "Skyvault billing and cost for each plan.")
    first = ranked("Skyvault", plain, price, role="finance analyst")[0]
    assert first.hit.url == price[0] and "pricing" in first.why
    assert urls(ranked("Skyvault", plain, price))[0] == plain[0]


# --- pages that can't be read ---


def test_slow_pages_stay_in_play_but_dead_ones_come_last_or_go():
    results = ranked("Dorn ferry", A, B, C, problems={A[0]: "timeout", B[0]: "not_found"})
    assert B[0] not in urls(results) and A[0] in urls(results)


def test_a_site_that_refuses_us_is_shown_with_the_reason_after_one_that_answers():
    results = ranked("Dorn ferry", A, B, problems={A[0]: "blocked"})
    assert urls(results) == [B[0], A[0]] and "refused" in results[1].why


def test_a_copy_is_shown_once():
    long = " ".join(f"Boat {n} leaves pier {n + 3} early." for n in range(30))
    results = ranked("boat pier", ("https://a.test/x", "Boats", long), ("https://b.test/y", "Piers", long), C)
    assert urls(results)[0] == "https://a.test/x" and "https://b.test/y" not in urls(results)


# --- trust needs proof ---


@pytest.mark.parametrize("host, official", [
    ("www.isro.gov.in", True), ("www.mhlw.go.jp", True), ("www.gov.cn", True), ("www.gov.uk", True), ("www.korea.go.kr", True),
    ("service-public.gouv.fr", True), ("www.who.int", True), ("data.gov", True), ("www.planalto.gov.br", True),
    ("isro.evil.com", False), ("gov.in.evil.com", False), ("mygov.com", False), ("gov-in.org", False), ("india.com", False),
])
def test_only_a_state_ending_makes_a_government_site(host, official):
    assert is_government(host) is official


@pytest.mark.parametrize("url, query", [
    ("https://isro.evil.com/", "ISRO launch date"), ("https://www.mattress.com/", "best mattress"),
    ("https://python-lang.xyz/", "python list sort"), ("https://www.india.com/", "driving licence age in India"),
])
def test_a_name_in_the_address_proves_nothing(url, query):
    assert trust(Hit(url, "Official site"), "This is the official website.", query)[0] == 0.5


def test_an_official_page_that_does_not_answer_is_not_lifted():
    official = ("https://www.dorn.gov/news", "News", "The mayor opened a new library on Monday.")
    assert urls(ranked("Dorn ferry last departure", A, official))[0] == A[0]


def wikidata(sites):
    """A stand-in for Wikidata: name -> official website."""
    def reply(request):
        asked = request.url.params
        if asked["action"] == "wbsearchentities":
            name = asked["search"]
            found = [{"id": "Q1", "match": {"text": name}}] if name.lower() in sites else [{"id": "Q2", "match": {"text": f"{name} Inc"}}]
            return httpx.Response(200, json={"search": found})
        name = next(iter(sites))
        claim = {"mainsnak": {"datavalue": {"value": sites[name]}}, "rank": "normal"}
        return httpx.Response(200, json={"entities": {"Q1": {"claims": {"P856": [claim]}}}})
    return Owners(httpx.AsyncClient(transport=httpx.MockTransport(reply)))


def test_the_owner_of_a_site_is_looked_up_and_a_lookalike_is_not_believed():
    hits = [Hit("https://docs.fern.org/a", "A"), Hit("https://fern-help.com/b", "B"), Hit("https://blog.test/fern", "C")]
    marked = asyncio.run(wikidata({"fern": "https://www.fern.org/"}).mark("fern list sort", hits))
    assert [hit.official for hit in marked] == ["fern", "", ""]
    assert trust(marked[0], "", "fern list sort")[0] == 0.9


def test_a_broken_lookup_changes_nothing():
    broken = Owners(httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(500))))
    hits = [Hit("https://fern.org/", "Fern")]
    assert asyncio.run(broken.mark("fern", hits)) == hits


def test_hosts_are_cut_at_what_was_registered():
    assert site("docs.example.co.in") == "example.co.in" and site("a.b.example.com") == "example.com"
    assert claims("how to sort in Red Hat", [Hit("https://www.redhat.com/x", "")]) == ["Red Hat"]


# --- every language ---


@pytest.mark.parametrize("query, right, wrong", [
    ("富士山の高さ", "富士山の高さは3776メートルです。", "東京は日本の首都です。"),
    ("中国的首都", "北京是中国的首都。", "长江是最长的河流。"),
    ("भारत की राजधानी", "नई दिल्ली भारत की राजधानी है।", "गंगा एक नदी है।"),
    ("ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ", "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು.", "ಗಂಗಾ ಒಂದು ನದಿ."),
    ("عاصمة مصر", "القاهرة هي عاصمة مصر.", "النيل نهر طويل."),
    ("столица России", "Москва — столица России.", "Волга — длинная река."),
])
def test_words_are_matched_in_every_alphabet(query, right, wrong):
    scores = bm25(query, [wrong, right])
    assert scores[1] > scores[0]


def test_hindi_words_stay_whole():
    assert tokenize("राजधानी दिल्ली") == ["राजधानी", "दिल्ली"]


def test_a_question_in_another_language_may_get_pages_in_it():
    results = ranked("ताजमहल किसने बनवाया", ("https://hi.test/", "ताजमहल", "ताजमहल शाहजहाँ ने बनवाया था। " * 30), A)
    assert urls(results)[0] == "https://hi.test/"
