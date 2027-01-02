import asyncio
import json

import httpx
import pytest

from engine.config import Settings
from engine.models import Document, EngineError, Hit, QueryContext, Slice
from engine.match import bm25, rank_slices, table_score
from engine.rank import rank_hits
from engine.safety import check
from engine.search import TavilyProvider, build_search_url, make_provider

KEY = "tvly-secret"


def tavily(handler, key=KEY, age=None):
    async def run():
        provider = TavilyProvider(key, httpx.MockTransport(handler))
        try:
            return await provider.search("ferry times", 20, age)
        finally:
            await provider.aclose()

    return asyncio.run(run())


def test_tavily_request_and_reply():
    sent = []

    def handler(request):
        sent.append(request)
        results = [
            {"url": "https://a.test/x#y", "title": "A", "content": "c", "published_date": "2026-01-02"},
            {"url": "https://a.test/x", "title": "Duplicate"},
            {"url": "ftp://b.test", "title": "Bad"},
            {"url": "https://c.test/", "title": None, "published_date": None},
        ]
        return httpx.Response(200, json={"results": results})

    hits = tavily(handler, age=30)
    assert hits == [Hit("https://a.test/x", "A", "c", "2026-01-02"), Hit("https://c.test/", "c.test")]
    assert sent[0].headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(sent[0].content)
    assert set(body) == {"query", "max_results", "include_published_date", "start_date"}


def drop(request):
    raise httpx.ConnectError(f"failed with {KEY}")


@pytest.mark.parametrize(
    "handler, key",
    [
        (lambda r: httpx.Response(401, text=KEY), KEY),
        (lambda r: httpx.Response(429), KEY),
        (lambda r: httpx.Response(200, text="<html>"), KEY),
        (drop, KEY),
        (drop, ""),
        (drop, "bad\nkey"),
        (drop, "clé"),
    ],
)
def test_tavily_failures_are_clean(handler, key):
    with pytest.raises(EngineError) as caught:
        tavily(handler, key)
    assert caught.value.code == "internal" and KEY not in caught.value.message


def test_provider_is_chosen_by_name_and_key_stays_hidden():
    settings = Settings(tavily_api_key=KEY)
    assert isinstance(make_provider(settings).web, TavilyProvider)
    assert KEY not in repr(settings)
    with pytest.raises(SystemExit):
        make_provider(Settings(search_provider="nope"))


@pytest.mark.parametrize(
    "template, url",
    [
        ("https://a.test/s?q={query}", "https://a.test/s?q=a%26b%20c"),
        ("https://a.test/s?q=", "https://a.test/s?q=a%26b+c"),
        ("https://a.test/s?lang=en&term=", "https://a.test/s?lang=en&term=a%26b+c"),
        ("https://a.test/s", "https://a.test/s?q=a%26b+c"),
        ("https://a.test/s?page=1", "https://a.test/s?page=1&q=a%26b+c"),
        ("https://a.test/s?q=ready", "https://a.test/s?q=ready"),
    ],
)
def test_search_url_forms(template, url):
    assert build_search_url(template, "a&b c") == url


def test_bm25_prefers_the_matching_text():
    scores = bm25("when does the ferry leave", ["the the the when", "Ferries and a ferry leave", "x"])
    assert scores[1] > scores[0] == scores[2] == 0
    assert bm25("x", []) == [] and bm25("", ["a"]) == [0]


def test_a_matching_page_title_does_not_lift_a_tiny_slice():
    tiny = Slice("a", "section", "Kettle descaling", ("Kettle descaling",), "Skip to content")
    path = ("Kettle descaling", "Method")
    real = Slice("b", "section", "Method", path, "To descale the kettle, boil vinegar. " * 9)
    assert rank_slices([tiny, real], "kettle descaling")[0] is real


@pytest.mark.parametrize(
    "text, walled",
    [
        ("Log in to view 14 replies.", True),
        ("You must be logged in to read this thread.", True),
        ("Please log in.", True),
        ("Please log in to leave a comment. " + "Public words. " * 200, False),
        ("Log in to comment.", False),
    ],
)
def test_login_wall_wording(text, walled):
    doc = Document("u", 200, "t", None, (Slice("a", "section", "t", ("t",), text),))
    assert [w.code for w in check(doc)] == (["login_required"] if walled else [])


def _table(name, title, *lines):
    return Slice(name, "table", title, ("Report", title), "\n".join(lines))


def test_table_whose_row_name_and_dates_match_comes_first():
    filler = [f"Item {i} | {i} | {i}" for i in range(60)]
    sheet = _table("a", "Balance Sheets", " | May 31, 2021 | May 31, 2020", *filler, "Inventories | 7 | 8")
    older = _table("b", "Balance Sheets", " | May 31, 2016 | May 31, 2015", *filler, "Inventories | 5 | 6")
    text = "Inventory rose in 2021. Our inventory at May 31 was held in ports. " * 3
    prose = Slice("c", "section", "Inventory", ("Report", "Inventory"), text)
    ranked = rank_slices([prose, older, sheet], "inventory at May 31, 2021")
    assert ranked[0] is sheet


def test_table_that_does_not_match_gets_no_lift():
    table = _table("a", "Crew", "Name | Port", "Ann | Hull")
    assert table_score(table, "total assets 2021") == 0
    prose = Slice("b", "section", "Assets", ("Report", "Assets"), "Total assets grew in 2021.")
    assert rank_slices([table, prose], "total assets 2021")[0] is prose


def test_role_search_preserves_completed_results_when_variant_times_out():
    from engine.search import search_for_role

    shared, other = Hit("u", "Shared"), Hit("v", "Other")

    async def lookup(q):
        if q.endswith("billing"):
            await asyncio.sleep(5)
        return [other, other, shared]

    hits = asyncio.run(search_for_role(lookup, "query", "finance", timeout=0.05))
    assert hits == [other, shared]


def test_tracking_variants_share_one_vote_but_page_parameters_stay():
    from engine.search import search_for_role
    async def lookup(q):
        return [Hit("https://pine.test/?p=1" + suffix, "Guide") for suffix in
                ("&refer=friend", "&ref=other", "&utm_source=mail", "")] + [Hit("https://pine.test/?p=2", "Next")]
    hits = asyncio.run(search_for_role(lookup, "guide", None))
    assert len(hits) == 2 and hits[-1].url.endswith("p=2")


def test_pdf_page_fragments_and_tracking_share_a_result():
    from engine.search import search_for_role

    async def lookup(query):
        base = "https://court.test/decision.pdf"
        return [Hit(base + suffix, "Decision") for suffix in
                ("?_sp=abc#page=1", "?x8s3c6t9z1=#page=9", "?edition=corrected")]

    assert len(asyncio.run(search_for_role(lookup, "decision", None))) == 2


def test_filler_words_do_not_trigger_extra_searches():
    from engine.search import role_topics

    assert role_topics("a of the") == ()
    assert role_topics("a teacher of music") == ("teacher music",)


def test_page_without_readable_text_comes_after_readable_ones():
    from engine.models import Candidate
    from engine.rank import order_candidates

    empty = Candidate(Hit("https://a.test/", "Longest river"), Document("https://a.test/", 200, "", None, ()))
    slice_ = Slice("a", "section", "", (), "The river is 900 km long.")
    full = Candidate(Hit("https://b.test/", "Rivers"), Document("https://b.test/", 200, "", None, (slice_,)))
    ranked = (order_candidates([empty, full], QueryContext("longest river")))
    assert ranked[0].hit == full.hit


# --- dates and editions ---


def opened(query, hits, days=None):
    from engine.extract import extract
    from engine.models import Candidate, FetchedPage
    from engine.rank import order_candidates

    found = []
    for hit, html in hits:
        page = FetchedPage(hit.url, 200, "text/html", html)
        found.append(Candidate(hit, extract(page)))
    return (order_candidates(found, QueryContext(query, max_age_days=days)))


def ordered_urls(query, hits):
    pages = [(hit, "<p>Readable reference material.</p>") for hit in hits]
    before = [item.hit.url for item in rank_hits(hits, QueryContext(query))]
    after = [item.hit.url for item in opened(query, pages)]
    assert before[0] == after[0]
    return after


def test_dates_from_metadata_text_and_paths_only():
    pages = [
        (Hit("https://x.test/info", "Info"),
         '<meta property="article:modified_time" content="2024-04-22"><p>Info here.</p>'),
        (Hit("https://x.test/news", "News"), "<p>Updated March 2, 2024.</p>"),
        (Hit("https://x.test/2024/02/29/post", "Post"), "<p>News here.</p>"),
        (Hit("https://x.test/2023-02-29/page", "Page"), "<p>Founded on 1999-01-01.</p>"),
    ]
    results = opened("latest news", pages)
    dates = {r.hit.title: r.hit.date for r in results}
    assert dates == {"Info": "2024-04-22", "News": "2024-03-02", "Post": "2024-02-29", "Page": None}


def test_age_limit_keeps_undated_fallback_and_marks_expired():
    from datetime import date, timedelta

    today = date.today()
    pages = [(Hit(f"https://river.test/{i}", "River levels", date=stamp), "<p>Water levels.</p>")
             for i, stamp in enumerate([(today - timedelta(days=8)).isoformat(), None,
                                        (today - timedelta(days=7)).isoformat()])]
    recent, unknown, expired = opened("River levels", pages, days=7)
    assert recent.hit == pages[2][0]
    assert "unverified" in unknown.why and "Older" in expired.why


def test_search_dates_skip_events_and_use_machine_readable_times():
    from engine.models import FetchedPage
    from engine.search import _hits_from_html, _hits_from_json

    url = "https://x.test/search"
    html = """<ul><li><a href="/a">Meeting on 2023-10-01</a></li>
              <li><a href="/b">Report</a><time datetime="2024-01-01">January</time></li></ul>"""
    hits = _hits_from_html(FetchedPage(url, 200, "text/html", html))
    assert [h.date for h in hits] == [None, "2024-01-01"]
    data = [{"url": "/a", "datePublished": "2023-05-01", "dateModified": "2024-05-01"}]
    assert _hits_from_json(data, url)[0].date == "2024-05-01"


@pytest.mark.parametrize("bad", ["not available", "2023-02-29", "03/04/2025"])
def test_broken_metadata_does_not_hide_valid_fallback(bad):
    from engine.search import _hits_from_json

    data = [{"url": "/item", "dateModified": bad, "updated": "2025-06-03",
             "datePublished": "2020-01-01"}]
    assert _hits_from_json(data, "https://paper.test/")[0].date == "2025-06-03"


@pytest.mark.parametrize("path", ["2024-02/29", "2024/02-29", "2023/02/29", "2024/02"])
def test_incomplete_or_inconsistent_paths_are_undated(path):
    hit = Hit(f"https://paper.test/{path}/entry", "Paper bulletin")
    result, = opened("latest Paper bulletin", [(hit, "<p>Read the bulletin.</p>")])
    assert result.hit.date is None


def test_future_publication_cannot_pass_an_age_limit():
    from datetime import date, timedelta

    today = date.today()
    hits = [Hit(f"https://paper.test/{i}", "Paper bulletin", date=(today + timedelta(days=i)).isoformat())
            for i in [90, 0]]
    pages = [(hit, "<p>Read the bulletin.</p>") for hit in hits]
    current, future = opened("latest Paper bulletin", pages, days=3)
    assert current.hit == hits[1]
    assert future.hit.date is None and "unverified" in future.why


@pytest.mark.parametrize("label", ["beta", "alpha 2", "RC1", "release candidate", "preview"])
def test_stable_docs_beat_previews_unless_requested(label):
    stable = Hit("https://fern.test/v7/", "Fern v7 manual")
    preview = Hit("https://fern.test/v8/", f"Fern v8 {label} manual")
    hits = [preview, stable]
    assert ordered_urls("Fern documentation", hits)[0] == stable.url
    assert ordered_urls(f"Fern v8 {label} documentation", hits)[0] == preview.url


@pytest.mark.parametrize("suffix", ["rc1", "a2", "b3"])
def test_attached_preview_marker_in_version(suffix):
    stable = Hit("https://elm.test/manual", "Elm v4.0 manual")
    upcoming = Hit("https://elm.test/next", f"Elm v5.0{suffix} manual")
    assert ordered_urls("Elm documentation", [upcoming, stable])[0] == stable.url
    assert ordered_urls(f"Elm v5.0{suffix} documentation", [stable, upcoming])[0] == upcoming.url


# --- pages that hold the answer ---


def page(url, title, *texts, table="", problem=""):
    """One search result, opened unless it has a problem."""
    from engine.models import Candidate

    slices = [Slice(str(i), "section", "", (), text) for i, text in enumerate(texts)]
    if table:
        slices.append(Slice("t", "table", title, (title,), table))
    doc = None if problem else Document(url, 200, title, None, tuple(slices))
    return Candidate(Hit(url, title, texts[0][:200] if texts else ""), doc, problem=problem)


def best_first(query, *pages):
    from engine.rank import order_candidates

    return [item.hit.url for item in (order_candidates(list(pages), QueryContext(query)))]


# --- language and publisher ---


def test_translation_ranks_just_below_the_same_page_in_the_language_of_the_query():
    english = page("https://fern.test/3/en/start", "Fern 3 manual", "This is how the program starts and what it does with the files. " * 9)
    german = page("https://fern.test/3/de/start", "Fern 3 manual", "Das ist der Start und die Datei ist nicht das Programm. " * 9)
    greek = page("https://fern.test/3/el/start", "Fern 3 manual", "Αυτό είναι το εγχειρίδιο για το πρόγραμμα. " * 12)
    urls = best_first("latest Fern documentation", greek, german, english)
    assert urls[0] == english.hit.url and len(urls) == 3
    assert best_first("latest Fern documentation", greek) == [greek.hit.url]
    hits = [Hit("https://fern.test/el/3/", "Fern 3 manual"), Hit("https://fern.test/3/", "Fern 3 manual")]
    assert rank_hits(hits, QueryContext("Fern documentation"))[0].hit == hits[1]


# --- first-hand tests and paid lists ---

REAL_TEST = ("We ran each queue on one server for a month. Fernq handled 10,000 jobs with a 12 ms median, "
             "used 80 MB and lost 0 jobs. Mossq took 45 ms and used 310 MB.")


# --- search variants ---


def test_search_is_tried_again_once_when_every_variant_failed():
    from engine.search import search_for_role

    asked = []

    async def lookup(q):
        asked.append(q)
        if len(asked) == 1 or q == "down":
            raise EngineError("internal", "No answer.")
        return [Hit("https://fern.test/", "Fern")]

    assert len(asyncio.run(search_for_role(lookup, "fern", None))) == 1
    with pytest.raises(EngineError):
        asyncio.run(search_for_role(lookup, "down", None))
    assert asked == ["fern", "fern", "down", "down"]


# --- a short list ---


def short_list(query, *pages, role=None):
    from engine.rank import rank_candidates

    return [item.hit.url for item in asyncio.run(rank_candidates(list(pages), QueryContext(query, role)))]


TEXT = " ".join(f"Valve {n} on the fern pump opens at a pressure of {n * 7} bar when it is {n + 40} degrees." for n in range(30))


def test_if_no_page_could_be_read_all_results_are_kept():
    pages = [page(f"https://{name}.test/", "Fern", problem="blocked") for name in "abcdef"]
    assert len(short_list("fern", *pages)) == 6


def test_reasons_are_short():
    from engine.rank import rank_candidates

    result, = asyncio.run(rank_candidates([page("https://a.test/", "Fern", TEXT)], QueryContext("fern", "gardener of pumps")))
    assert len(result.why) <= 80


def test_a_site_search_is_also_asked_in_the_other_number():
    from engine.search import other_number

    assert other_number("what is a field oven") == "field ovens"
    assert other_number("spare gaskets") == "spare gasket"
    assert other_number("lot BW-22") is None and other_number("oven") is None


# --- a second page for a job type ---


