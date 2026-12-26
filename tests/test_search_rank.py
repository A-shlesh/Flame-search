import asyncio
import json

import httpx
import pytest

from engine.config import Settings
from engine.models import Document, EngineError, Hit, QueryContext, Slice
from engine.rank import bm25, rank_hits, rank_slices, table_score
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
    assert isinstance(make_provider(settings), TavilyProvider)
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


def test_hits_are_ranked_with_a_reason_and_neutral_trust():
    hits = [Hit("u1", "Roses", "Soil."), Hit("u2", "News", "Hello. The ferry leaves at 9. Bye.")]
    top = rank_hits([hits[0], hits[0], hits[1]], QueryContext("ferry leaves"))[0]
    assert (top.hit.url, top.why, top.trust) == ("u2", "The ferry leaves at 9.", 0.5)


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
def test_opened_evidence_and_role_change_first_result():
    from engine.models import Candidate
    from engine.rank import rank_candidates

    texts = ["Cost pricing and billing fees", "API limits and implementation integration",
             "Isolation permissions and patching vulnerabilities", "We measured 40 ms latency."]
    texts += ["Top 10 latency tips"] * 3
    found = []
    for i, text in enumerate(texts):
        hit = Hit(f"https://source{i}.test/", "Guide")
        doc = Document(hit.url, 200, "Guide", None, (Slice("a", "section", "", (), text),))
        found.append(Candidate(hit, doc))
    for i, role in enumerate(["finance", "engineering", "security"]):
        ranked = asyncio.run(rank_candidates(found, QueryContext("guide", role)))
        assert ranked[0].hit == found[i].hit
    ranked = asyncio.run(rank_candidates(found[3:], QueryContext("latency")))
    assert ranked[0].hit == found[3].hit


def test_role_search_preserves_completed_results_when_variant_times_out():
    from engine.search import search_for_role

    shared, other = Hit("u", "Shared"), Hit("v", "Other")

    async def lookup(q):
        if q.endswith("fees"):
            await asyncio.sleep(5)
        if q.endswith("pricing"):
            return [shared]
        return [other, other, shared]

    hits = asyncio.run(search_for_role(lookup, "query", "finance", timeout=0.05))
    assert hits == [shared, other]


@pytest.mark.parametrize("role", ["finance", "engineering", "security"])
def test_original_beats_blog_with_role_keywords(role):
    from engine.models import Candidate
    from engine.rank import rank_candidates
    from engine.search import role_topics

    topic = " ".join(role_topics(role))
    official = Hit("https://docs.pine.test/plans", "Pine runtime plans")
    blog = Hit("https://example.test/list", "Pine runtime plans " + topic)
    ctx = QueryContext("Pine runtime plans", role)
    assert rank_hits([blog, official], ctx)[0].hit == official
    pages = [Candidate(h, None, problem="timeout") for h in (blog, official)]
    top = asyncio.run(rank_candidates(pages, ctx))[0]
    assert top.hit == official and "slow to open" in top.why.lower()


@pytest.mark.parametrize("query,title,wrong", [
    ("Larch 2024 annual report", "Larch 2024 annual report", "Larch 2023 annual report"),
    ("Elm v. Reed opinion", "Elm v. Reed", "Elm v. Green"),
])
def test_exact_primary_document_survives_timeout(query, title, wrong):
    from engine.models import Candidate
    from engine.rank import rank_candidates
    wanted = Hit("https://records.gov/a", title, "A discussion of top 10 and affiliate links.")
    other = Hit("https://records.gov/b", wrong)
    doc = Document(other.url, 200, wrong, None, (Slice("s", "section", "", (), wanted.snippet),))
    found = [Candidate(other, doc), Candidate(wanted, None, problem="timeout")]
    result = asyncio.run(rank_candidates(found, QueryContext(query)))
    assert result[0].hit == wanted and all(r.trust > 0.3 for r in result)


def test_role_explanation_uses_evidence_and_skips_filler():
    from engine.models import Candidate
    from engine.rank import rank_candidates
    hit = Hit("https://pine.test", "Guide", "Cooking times for beans.")
    result, = asyncio.run(rank_candidates([Candidate(hit, None)], QueryContext("beans", "a fan of cooking")))
    assert hit.snippet in result.why and "Covers a" not in result.why


def test_tracking_variants_share_one_vote_but_page_parameters_stay():
    from engine.search import search_for_role
    async def lookup(q):
        return [Hit("https://pine.test/?p=1" + suffix, "Guide") for suffix in
                ("&refer=friend", "&ref=other", "&utm_source=mail", "")] + [Hit("https://pine.test/?p=2", "Next")]
    hits = asyncio.run(search_for_role(lookup, "guide", None))
    assert len(hits) == 2 and hits[-1].url.endswith("p=2")


def test_filing_date_alone_cannot_outweigh_matching_issuer():
    query = QueryContext("Juniper 2021 annual report")
    wrong = Hit("https://records.gov/filings/20211231", "Maple annual report")
    right = Hit("https://records.gov/a", "Juniper annual report", "Fiscal year ended 2021-07-17.")
    assert rank_hits([wrong, right], query)[0].hit == right


def test_case_with_versus_requires_both_parties():
    query = QueryContext("Wren versus Finch opinion")
    wrong = Hit("https://court.gov/a", "Wren versus Heron opinion")
    right = Hit("https://court.gov/b", "Wren v. Finch")
    assert rank_hits([wrong, right], query)[0].hit == right


def test_publisher_page_beats_community_discussion_on_its_domain():
    ctx = QueryContext("Sorrel compute pricing", "finance")
    forum = Hit("https://forum.sorrel.test/a", "Sorrel compute pricing billing fees")
    official = Hit("https://www.sorrel.test/pricing", "Sorrel pricing")
    assert rank_hits([forum, official], ctx)[0].hit == official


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


def test_opinion_beats_official_pages_that_only_cite_it():
    from engine.models import Candidate
    from engine.rank import rank_candidates

    def opened(url, title, text):
        doc = Document(url, 200, title, None, (Slice("a", "section", "", (), text),) if text else ())
        return Candidate(Hit(url, title, "Harlow v. Venn, 12 F.4th 34 (9th Cir. 2021)"), doc)

    brief = opened("https://www.court.gov/brief.pdf", "Brief for the respondent", "See Harlow v. Venn.")
    opinion = opened("https://cases.test/harlow", "Harlow v. Venn (2021)", "The judgment is affirmed.")
    ranked = asyncio.run(rank_candidates([brief, opinion], QueryContext("Harlow v. Venn 12 F.4th 34")))
    assert ranked[0].hit == opinion.hit


def test_page_without_readable_text_comes_after_readable_ones():
    from engine.models import Candidate
    from engine.rank import rank_candidates

    empty = Candidate(Hit("https://a.test/", "Longest river"), Document("https://a.test/", 200, "", None, ()))
    slice_ = Slice("a", "section", "", (), "The river is 900 km long.")
    full = Candidate(Hit("https://b.test/", "Rivers"), Document("https://b.test/", 200, "", None, (slice_,)))
    ranked = asyncio.run(rank_candidates([empty, full], QueryContext("longest river")))
    assert ranked[0].hit == full.hit


# --- dates and editions ---


def opened(query, hits, days=None):
    from engine.extract import extract
    from engine.models import Candidate, FetchedPage
    from engine.rank import rank_candidates

    found = []
    for hit, html in hits:
        page = FetchedPage(hit.url, 200, "text/html", html)
        found.append(Candidate(hit, extract(page)))
    return asyncio.run(rank_candidates(found, QueryContext(query, max_age_days=days)))


def ordered_urls(query, hits):
    pages = [(hit, "<p>Readable reference material.</p>") for hit in hits]
    before = [item.hit.url for item in rank_hits(hits, QueryContext(query))]
    after = [item.hit.url for item in opened(query, pages)]
    assert before[0] == after[0]
    return after


def test_numeric_versions_current_alias_and_explicit_archive():
    old = Hit("https://lark.test/docs/2.9/start", "Lark start (archived)")
    new = Hit("https://lark.test/docs/2.10/start", "Lark start")
    current = Hit("https://lark.test/docs/current/start", "Lark start")
    query = "Lark start documentation"
    assert ordered_urls(query, [old, new, current]) == [current.url, new.url, old.url]
    assert ordered_urls(query + " version 2.9", [new, current, old])[0] == old.url
    older = Hit("https://lark.test/docs/2.8/start", "Lark start")
    assert ordered_urls(query, [older, new])[0] == new.url


@pytest.mark.parametrize("word", ["latest", "newest", "most recent"])
def test_previous_is_a_distinct_edition_even_with_duplicate_results(word):
    hits = [Hit(f"https://atlas.test/{i}", f"Atlas rainfall survey {year}", date=f"{year}-01-0{i+1}")
            for i, year in enumerate([2021, 2024, 2024, 2023])]
    hits.insert(0, Hit("https://atlas.test/news", "Atlas sports news 2025"))
    urls = ordered_urls(f"{word} Atlas rainfall survey and the one before it", hits)
    assert urls[:2] == ["https://atlas.test/1", "https://atlas.test/3"]
    assert ordered_urls("Atlas rainfall survey 2021", hits)[0] == "https://atlas.test/0"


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
    assert "No date" in next(r.why for r in results if r.hit.title == "Page")


def test_age_limit_keeps_undated_fallback_and_marks_expired():
    from datetime import date, timedelta

    today = date.today()
    pages = [(Hit(f"https://river.test/{i}", "River levels", date=stamp), "<p>Water levels.</p>")
             for i, stamp in enumerate([(today - timedelta(days=8)).isoformat(), None,
                                        (today - timedelta(days=7)).isoformat()])]
    recent, unknown, expired = opened("River levels", pages, days=7)
    assert recent.hit == pages[2][0]
    assert "unverified" in unknown.why and "Older" in expired.why


def test_original_beats_new_copy_and_readable_history_beats_social_post():
    original = Hit("https://lark.test/history", "Lark history", date="2020-01-01")
    copy = Hit("https://other.test/story", "Lark history", date="2025-01-01")
    assert ordered_urls("latest Lark history", [copy, original])[0] == original.url
    social = Hit("https://social.test/posts/99", "When was Lark founded?")
    assert ordered_urls("When was Lark founded?", [social, original])[0] == original.url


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


def test_archived_host_and_social_post_lose_to_readable_history():
    archive = Hit("https://www-archive.lark.test/about", "Lark founded")
    post = Hit("https://lark.test/status/42", "When was Lark founded?")
    history = Hit("https://lark.test/history", "Lark history")
    assert ordered_urls("When was Lark founded?", [archive, post, history])[0] == history.url


def test_same_year_updates_use_real_dates_and_skip_stale_docs():
    old = Hit("https://lark.test/old", "Lark bulletin", date="2024-02-21")
    new = Hit("https://lark.test/new", "Lark bulletin", date="2024-10-10")
    assert ordered_urls("latest Lark bulletin", [old, new])[0] == new.url
    replaced = Hit("https://lark.test/docs/v13/", "Lark manual (superseded)")
    active = Hit("https://lark.test/docs/v12/", "Lark manual")
    assert ordered_urls("Lark manual", [replaced, active])[0] == active.url


def test_manual_footer_version_does_not_replace_the_release_in_the_title():
    hits = [Hit(f"https://lark.test/4.2/{i}", f"Changes {label} — Lark 4.2.1 documentation")
            for i, label in enumerate(["index", "Lark 4.1", "Lark 4.2", "Lark 4.2"])]
    urls = ordered_urls("latest and previous Lark editions", hits)
    assert urls[:2] == [hits[2].url, hits[1].url]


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
    assert result.hit.date is None and "No date" in result.why


def test_future_publication_cannot_pass_an_age_limit():
    from datetime import date, timedelta

    today = date.today()
    hits = [Hit(f"https://paper.test/{i}", "Paper bulletin", date=(today + timedelta(days=i)).isoformat())
            for i in [90, 0]]
    pages = [(hit, "<p>Read the bulletin.</p>") for hit in hits]
    current, future = opened("latest Paper bulletin", pages, days=3)
    assert current.hit == hits[1]
    assert future.hit.date is None and "unverified" in future.why


def test_latest_two_docs_does_not_interpret_the_count_as_version_two():
    from itertools import permutations

    hits = [Hit(f"https://fern.test/v{v}/", f"Fern manual v{v}") for v in ["2", "9", "10", "10.1"]]
    for order in permutations(hits):
        assert ordered_urls("latest 2 Fern documentation", order)[:2] == [hits[3].url, hits[2].url]


def test_previous_annual_edition_skips_dated_reprints_and_software_versions():
    hits = [
        Hit("https://fern.test/annual", "Fern survey 2025"),
        Hit("https://fern.test/reprint", "Fern survey 2025", date="2025-04-12"),
        Hit("https://fern.test/tools", "Fern survey software v9"),
        Hit("https://fern.test/previous", "Fern survey 2024"),
    ]
    urls = ordered_urls("latest and previous Fern survey", hits)
    assert urls[:2] == [hits[0].url, hits[3].url]


def test_previous_edition_respects_age_limit():
    from datetime import date

    stamp = date.today().isoformat()
    hits = [Hit(f"https://fern.test/{i}", f"Fern survey {year}", date=day)
            for i, (year, day) in enumerate([(2025, stamp), (2025, stamp), (2024, "2020-05-01")])]
    results = opened("latest and previous Fern survey", [(h, "<p>Survey.</p>") for h in hits], 7)
    assert results[-1].hit == hits[2]


def test_dated_url_is_not_a_manual_version():
    dated = Hit("https://fern.test/2025/01/10/intro", "Fern manual")
    version = Hit("https://fern.test/docs/v9/intro", "Fern manual")
    assert ordered_urls("Fern manual", [dated, version])[0] == version.url


def test_explicit_version_cannot_promote_an_unrelated_product():
    other = Hit("https://pine.test/v3/", "Pine data loader v3")
    relevant = Hit("https://fern.test/v4/", "Fern data loader v4")
    assert ordered_urls("Fern data loader version 3", [other, relevant])[0] == relevant.url


@pytest.mark.parametrize("label", ["beta", "alpha 2", "RC1", "release candidate", "preview"])
def test_stable_docs_beat_previews_unless_requested(label):
    stable = Hit("https://fern.test/v7/", "Fern v7 manual")
    preview = Hit("https://fern.test/v8/", f"Fern v8 {label} manual")
    hits = [preview, stable]
    assert ordered_urls("Fern documentation", hits)[0] == stable.url
    assert ordered_urls(f"Fern v8 {label} documentation", hits)[0] == preview.url


def test_previous_release_skips_a_preview_between_stable_versions():
    hits = [Hit(f"https://fern.test/{i}/", f"Fern v{v} manual") for i, v in enumerate(["7", "7.5 beta", "8"])]
    urls = ordered_urls("latest and previous Fern documentation", hits)
    assert urls[:2] == [hits[2].url, hits[0].url]


def test_preview_feature_in_manual_is_not_a_preview_release():
    old = Hit("https://fern.test/v7/", "Fern v7 print preview")
    new = Hit("https://fern.test/v8/", "Fern v8 print preview")
    assert ordered_urls("Fern print preview documentation", [old, new])[0] == new.url


def test_numbered_manual_home_beats_release_notes_for_generic_docs():
    guide = Hit("https://elm.test/3.13/", "3.13 Documentation")
    notes = Hit("https://elm.test/3.14/changes/3.13.html", "Changes in Elm 3.13 — Elm 3.14 Documentation")
    assert ordered_urls("Elm 3.13 documentation", [notes, guide])[0] == guide.url
    assert ordered_urls("Changes in Elm 3.13", [guide, notes])[0] == notes.url


def test_current_alias_without_trailing_slash():
    old = Hit("https://elm.test/docs/v2", "Elm reference")
    current = Hit("https://elm.test/docs/stable", "Elm reference")
    assert ordered_urls("Elm documentation", [old, current])[0] == current.url


@pytest.mark.parametrize("suffix", ["rc1", "a2", "b3"])
def test_attached_preview_marker_in_version(suffix):
    stable = Hit("https://elm.test/manual", "Elm v4.0 manual")
    upcoming = Hit("https://elm.test/next", f"Elm v5.0{suffix} manual")
    assert ordered_urls("Elm documentation", [upcoming, stable])[0] == stable.url
    assert ordered_urls(f"Elm v5.0{suffix} documentation", [stable, upcoming])[0] == upcoming.url
