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
    from engine.rank import order_candidates

    texts = ["Cost pricing and billing fees", "API limits and implementation integration",
             "Isolation permissions and patching vulnerabilities", "We measured 40 ms latency."]
    texts += ["Top 10 latency tips"] * 3
    found = []
    for i, text in enumerate(texts):
        hit = Hit(f"https://source{i}.test/", "Guide")
        doc = Document(hit.url, 200, "Guide", None, (Slice("a", "section", "", (), text),))
        found.append(Candidate(hit, doc))
    for i, role in enumerate(["finance", "engineering", "security"]):
        ranked = (order_candidates(found, QueryContext("guide", role)))
        assert ranked[0].hit == found[i].hit
    ranked = (order_candidates(found[3:], QueryContext("latency")))
    assert ranked[0].hit == found[3].hit


def test_role_search_preserves_completed_results_when_variant_times_out():
    from engine.search import search_for_role

    shared, other = Hit("u", "Shared"), Hit("v", "Other")

    async def lookup(q):
        if q.endswith("billing"):
            await asyncio.sleep(5)
        return [other, other, shared]

    hits = asyncio.run(search_for_role(lookup, "query", "finance", timeout=0.05))
    assert hits == [other, shared]


@pytest.mark.parametrize("role", ["finance", "engineering", "security"])
def test_original_beats_blog_with_role_keywords(role):
    from engine.models import Candidate
    from engine.rank import order_candidates
    from engine.search import role_topics

    topic = " ".join(role_topics(role))
    official = Hit("https://docs.pine.test/plans", "Pine runtime plans")
    blog = Hit("https://example.test/list", "Pine runtime plans " + topic)
    ctx = QueryContext("Pine runtime plans", role)
    assert rank_hits([blog, official], ctx)[0].hit == official
    pages = [Candidate(h, None, problem="timeout") for h in (blog, official)]
    top = (order_candidates(pages, ctx))[0]
    assert top.hit == official and "slow to open" in top.why.lower()


@pytest.mark.parametrize("query,title,wrong", [
    ("Larch 2024 annual report", "Larch 2024 annual report", "Larch 2023 annual report"),
    ("Elm v. Reed opinion", "Elm v. Reed", "Elm v. Green"),
])
def test_exact_primary_document_survives_timeout(query, title, wrong):
    from engine.models import Candidate
    from engine.rank import order_candidates
    wanted = Hit("https://records.gov/a", title, "A discussion of top 10 and affiliate links.")
    other = Hit("https://records.gov/b", wrong)
    doc = Document(other.url, 200, wrong, None, (Slice("s", "section", "", (), wanted.snippet),))
    found = [Candidate(other, doc), Candidate(wanted, None, problem="timeout")]
    result = (order_candidates(found, QueryContext(query)))
    assert result[0].hit == wanted and all(r.trust > 0.3 for r in result)


def test_role_explanation_uses_evidence_and_skips_filler():
    from engine.models import Candidate
    from engine.rank import order_candidates
    hit = Hit("https://pine.test", "Guide", "Cooking times for beans.")
    result, = (order_candidates([Candidate(hit, None)], QueryContext("beans", "a fan of cooking")))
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
    from engine.rank import order_candidates

    def opened(url, title, text):
        doc = Document(url, 200, title, None, (Slice("a", "section", "", (), text),) if text else ())
        return Candidate(Hit(url, title, "Harlow v. Venn, 12 F.4th 34 (9th Cir. 2021)"), doc)

    brief = opened("https://www.court.gov/brief.pdf", "Brief for the respondent", "See Harlow v. Venn.")
    opinion = opened("https://cases.test/harlow", "Harlow v. Venn (2021)", "The judgment is affirmed.")
    ranked = (order_candidates([brief, opinion], QueryContext("Harlow v. Venn 12 F.4th 34")))
    assert ranked[0].hit == opinion.hit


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


def test_full_opinion_beats_a_case_brief():
    title = "Harlow v. Venn"
    brief = page("https://study.test/case-briefs/harlow", title + " case brief", "Harlow v. Venn summary: notice, facts, rule.")
    text = ("Certiorari to the court of appeals. Judge Ames delivered the opinion of the court. "
            "We hold that notice was due. The judgment is reversed and remanded. ") * 150
    opinion = page("https://cases.test/12", title, text)
    assert best_first("Harlow v. Venn majority opinion notice", brief, opinion)[0] == opinion.hit.url


def test_full_table_of_the_asked_year_beats_team_news_and_social_media():
    rows = "\n".join(f"{i} | Land{chr(64 + i)} | {i} | {i + 2} | {i + 9}" for i in range(1, 20))
    table = "Rank | Nation | Gold | Silver | Total\n" + rows + "\n20 | Norland | 3 | 4 | 7"
    full = page("https://ref.test/a", "2012 Winter Rowing Games medal table", table=table)
    other = page("https://ref.test/b", "2016 Winter Rowing Games medal table", table=table)
    news = page("https://rowing.test/n", "Norland at the Rowing Games", "Norland won medals at the 2012 Rowing Games.")
    social = page("https://www.instagram.com/x", "2012 Rowing Games medal table Norland", "2012 medal table Norland")
    urls = best_first("2012 Rowing Games medal table Norland total medals", social, news, other, full)
    assert urls[0] == full.hit.url and urls[-1] == social.hit.url


def test_newest_as_of_a_day_ignores_later_releases_and_trackers():
    def notes(version, day):
        return page(f"https://fern-lang.test/{version}", f"Fern {version} released", f"Fern {version} was released on {day}.")

    later, wanted, patch = notes("4.0", "2025-05-02"), notes("3.9.0", "2025-01-10"), notes("3.9.1", "2025-02-20")
    tracker = page("https://dates.test/fern", "Fern end of life dates", "Fern support dates for the newest stable release.")
    query = "newest stable Fern release as of March 1, 2025"
    urls = best_first(query, tracker, later, patch, wanted)
    assert urls[0] == wanted.hit.url and urls.index(later.hit.url) > urls.index(patch.hit.url)


def test_filing_for_the_asked_period_beats_quarters_and_other_years():
    title = "Larch Corp 10-K"
    right = page("https://records.gov/larch-20230531.htm", title, "Larch Corp annual report.")
    later = page("https://records.gov/larch-20240531.htm", title, "Larch Corp annual report 2023.")
    quarter = page("https://records.gov/larch-20230228x10q.htm", "Larch Corp 10-Q", "Larch Corp 2023 balance sheet.")
    query = "Larch Corp FY2023 Form 10-K balance sheet inventories May 31, 2023"
    assert best_first(query, quarter, later, right)[0] == right.hit.url


def test_quarterly_results_and_search_pages_lose_to_the_annual_report():
    release = page("https://records.gov/q322_results.htm", "Larch Corp results", "Larch Corp 2022 balance sheet assets.")
    search = page("https://larch.test/?q=2022+10-K", "Larch Corp 10-K 2022", "Larch Corp 10-K 2022 balance sheet assets.")
    annual = page("https://records.gov/larch-20221231.htm", "larch-20221231", "Larch Corp annual report 2022.")
    query = "Larch Corp FY2022 Form 10-K balance sheet assets December 31, 2022"
    assert best_first(query, release, search, annual)[0] == annual.hit.url


def test_unread_page_comes_after_a_readable_answer():
    slow = page("https://peaks.test/", "How tall is Mount Alder?", "Mount Alder height", problem="timeout")
    read = page("https://atlas.test/alder", "Mount Alder", "Mount Alder is 4,120 metres tall.")
    assert best_first("How tall is Mount Alder?", slow, read)[0] == read.hit.url


def test_fact_page_with_the_amount_beats_one_that_defines_the_unit():
    unit = page("https://units.test/", "Metres per second", "Metre per second is a unit of speed. Sound and light use it. " * 5)
    fact = page("https://physics.test/", "Sound", "The speed of sound in air is 343 metres per second.")
    assert best_first("What is the speed of sound in metres per second?", unit, fact)[0] == fact.hit.url


def test_same_page_at_two_addresses_takes_one_top_place():
    text = "The Alder bridge opened in 1931. " * 20
    first, copy = page("https://ref.test/Alder", "Alder bridge", text), page("https://ref.test/Bridge", "Alder bridge", text)
    other = page("https://town.test/", "Bridges in town", "The Alder bridge opened in 1931.")
    assert best_first("When did the Alder bridge open?", first, copy, other)[-1] == copy.hit.url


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


@pytest.mark.parametrize("host, official", [
    ("www.fern-lang.test", True), ("fernproject.test", True), ("bigfern.test", True), ("fernfans.test", False),
])
def test_publisher_names_close_to_the_product(host, official):
    from engine.rank import trust_score

    hit = Hit(f"https://{host}/", "Fern")
    assert (trust_score(hit, QueryContext("Big Fern release")) == 0.95) is official


# --- first-hand tests and paid lists ---

REAL_TEST = ("We ran each queue on one server for a month. Fernq handled 10,000 jobs with a 12 ms median, "
             "used 80 MB and lost 0 jobs. Mossq took 45 ms and used 310 MB.")


def test_real_test_beats_lists_paid_by_commission():
    lists = [page(f"https://picks{i}.test/", "Best job queues compared",
                  "We tested the best job queue for 10,000 small jobs. We may earn a commission. Fernq takes 5 ms.")
             for i in range(3)]
    real = page("https://marta.test/", "Five queues, one month", REAL_TEST)
    from engine.rank import order_candidates

    query = QueryContext("which job queue for 10,000 small jobs on one server, based on a real test")
    ranked = (order_candidates([*lists, real], query))
    assert ranked[0].hit == real.hit and ranked[0].trust == 0.9
    assert all(item.trust == 0.3 for item in ranked[1:])


@pytest.mark.parametrize("url, title, text, trust", [
    ("https://a.test/", "Kettles", "We tested it. It boils in 90 seconds.", 0.6),
    ("https://a.test/", "Kettles", REAL_TEST + " We may earn a commission.", 0.5),
    ("https://records.gov/", "Guide to commissions", "Agents earn a commission.", 0.95),
])
def test_first_hand_trust_needs_strong_signs(url, title, text, trust):
    from engine.rank import _evidence

    assert _evidence(Hit(url, title), text, "kettles")[0] == trust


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


def test_unread_pages_copies_and_translations_are_left_out():
    urls = short_list(
        "fern pump valve pressure",
        page("https://a.test/pump", "Fern pump valve pressure", TEXT),
        page("https://b.test/copy", "Pump copy", TEXT + "Copied."),
        page("https://c.test/de", "Fern Pumpe", "Der Druck ist nicht das und die Pumpe ist eine der besten. " * 12),
        page("https://d.test/slow", "Fern pump valve pressure", problem="timeout"),
        page("https://e.test/other", "Fern pump care", "Clean the pump each spring and keep its valves dry. " * 9),
    )
    assert urls == ["https://a.test/pump", "https://e.test/other"]


def test_if_no_page_could_be_read_all_results_are_kept():
    pages = [page(f"https://{name}.test/", "Fern", problem="blocked") for name in "abcdef"]
    assert len(short_list("fern", *pages)) == 6


def test_the_standard_itself_is_enough():
    text = "A server that rejects early data answers with status 425. " * 30
    urls = short_list(
        "RFC 9999 early data status",
        page("https://blog.test/early", "RFC 9999 early data status explained", text + "Our blog."),
        page("https://www.rfc-editor.org/rfc/rfc9999.html", "RFC 9999", text),
    )
    assert urls == ["https://www.rfc-editor.org/rfc/rfc9999.html"]


def test_a_known_address_that_holds_another_case_is_not_trusted():
    query = "Alder v. Beacon, 12 F.3d 34 (2d Cir. 1993) opinion"
    wrong = page("https://static.case.law/f3d/12/html/0034-01.html", "Alder v. Beacon, 12 F.3d 34", "Cedar sued Dune. " * 90)
    right = page("https://court.test/alder", "Alder v. Beacon", "Alder v. Beacon. We affirm. We hold that Beacon owed it. " * 30)
    assert short_list(query, wrong, right)[0] == "https://court.test/alder"


def test_only_the_filing_of_the_asked_company_and_year():
    filing = "Larch Corp annual report 10-K balance sheet inventories 40 39 for the year. " * 9
    urls = short_list(
        "Larch Corp 2022 annual report balance sheet inventories",
        page("https://filings.gov/birch-10k-2022.htm", "Annual report 10-K 2022", filing.replace("Larch", "Birch")),
        page("https://filings.gov/larch-10k-2022.htm", "Larch Corp 10-K 2022", filing),
        page("https://filings.gov/larch-10q-2022q2.htm", "Larch Corp 10-Q 2022", filing + "Quarter."),
    )
    assert urls == ["https://filings.gov/larch-10k-2022.htm"]


def test_reasons_are_short():
    from engine.rank import rank_candidates

    result, = asyncio.run(rank_candidates([page("https://a.test/", "Fern", TEXT)], QueryContext("fern", "gardener of pumps")))
    assert len(result.why) <= 80


def test_a_site_search_is_also_asked_in_the_other_number():
    from engine.search import other_number

    assert other_number("what is a field oven") == "field ovens"
    assert other_number("spare gaskets") == "spare gasket"
    assert other_number("lot BW-22") is None and other_number("oven") is None


def test_a_page_that_surely_answers_is_kept_when_it_opens_slowly():
    from engine import sources
    from engine.models import Candidate
    from engine.rank import order_candidates
    query = "explorer who gave his name to the Fern River birth date"
    sure = Hit("https://en.wikipedia.org/wiki/Ada_Fern", "Ada Fern")
    text = "Tom Oak (born 4 May 1801) was an explorer who gave his name to a river. The Fern River has a birth date. " * 9
    other = Hit("https://en.wikipedia.org/wiki/Tom_Oak_(explorer)", "Tom Oak (explorer)")
    doc = Document(other.url, 200, other.title, None, (Slice("s-1", "section", other.title, (other.title,), text),))
    sources._keep(query, [sure])
    found = order_candidates([Candidate(other, doc), Candidate(sure, None, problem="timeout")], QueryContext(query))
    assert found[0].hit.url == sure.url


def test_the_best_result_of_the_web_search_is_the_third_one():
    from engine.rank import RankedHit, with_told
    ranked = [RankedHit(Hit(f"https://{name}.test/", name), 0.5, "") for name in "abcd"]
    told = Hit("https://e.test/", "E", "The bell weighs 900 kg.")
    assert [item.hit.title for item in with_told(ranked, [told], "How much does the bell weigh?")] == ["a", "b", "E"]
    assert with_told(ranked, [ranked[1].hit], "How much does the bell weigh?") == ranked


# --- a second page for a job type ---


def test_known_role_also_looks_for_its_companion_page():
    from engine.search import search_for_role

    asked = []

    async def lookup(query):
        asked.append(query)
        return [Hit(f"https://a.test/{len(asked)}", "Page")]

    asyncio.run(search_for_role(lookup, "Fernhost Jobs launch review", "security"))
    assert len(asked) == 2 and "encryption at rest" in asked[1]
    asked.clear()
    asyncio.run(search_for_role(lookup, "Fernhost Jobs launch review", "finance"))
    assert len(asked) == 1


def test_companion_page_is_the_most_general_one_of_the_product():
    from engine.rank import RankedHit, _companion_page, _main_page_first

    def ranked(url, title, trust=0.95):
        return RankedHit(Hit(url, title), trust, "")

    first = ranked("https://docs.fern.test/jobs/security.html", "Security in Fern Jobs")
    special = ranked("https://docs.fern.test/jobs/web-encryption.html", "Web page thumbnails encryption")
    general = ranked("https://docs.fern.test/jobs/encryption.html", "Data encryption at rest for Jobs")
    others = [ranked("https://docs.fern.test/mail/encryption.html", "Data encryption at rest for Mail"),
              ranked("https://blog.test/jobs/encryption", "Data encryption at rest", 0.5)]
    context = QueryContext("Fern Jobs launch review", "security")
    assert _companion_page([first, special, *others, general], context) == general
    assert _companion_page([first, *others], context) is None
    assert _main_page_first([general, special, first], context) == [first, general, special]
    assert _main_page_first([general, *others], context) == [general, *others]
    assert _companion_page([first, general], QueryContext("Fern Jobs launch review", "finance")) is None


def test_the_releases_own_page_is_kept_when_it_opens_slowly():
    from engine import sources
    from engine.models import Candidate
    from engine.rank import order_candidates
    query = "newest Fern 3.x minor series initial release as of June 1 2025"
    own = Hit("https://fern.test/log/3_49_0.html", "Fern 3.49 release notes")
    mirror = Hit("https://mirror.test/news", "Fern news: release 3.49")
    text = "2025-02-06 - Fern version 3.49 was released with many fixes. " * 5
    doc = Document(mirror.url, 200, mirror.title, None, (Slice("s-1", "section", mirror.title, (mirror.title,), text),))
    sources._official[query] = {own.url}
    found = order_candidates([Candidate(mirror, doc), Candidate(own, None, problem="timeout")], QueryContext(query))
    assert own.url in [item.hit.url for item in found]


def test_the_release_notes_come_before_the_plan_of_the_release():
    from engine import sources
    from engine.models import Candidate
    from engine.rank import order_candidates
    query = "Fern previous to latest LTS series as of December 31, 2025 official release notes original release date"
    sources._asked[query] = sources.Release("Fern", "4.2", "2023-04-03", "fern.test")
    notes, plan = Hit("https://docs.fern.test/en/4.2/releases/4.2/", "Fern 4.2 release notes"), Hit("https://www.fern.test/download/4.2/roadmap/", "Fern 4.2 roadmap")
    sources._official[query] = {notes.url}
    body = "Schedule. January 17, 2023: Fern 4.2 alpha. April 3, 2023: Fern 4.2 final. " * 4
    doc = lambda hit, text: Document(hit.url, 200, hit.title, None, (Slice("s-1", "section", hit.title, (hit.title,), text),))
    slow = [Candidate(plan, doc(plan, body)), Candidate(notes, None, problem="timeout")]
    read = [Candidate(plan, doc(plan, body)), Candidate(notes, doc(notes, "April 3, 2023. Welcome to Fern 4.2! These release notes cover the new features. " * 4))]
    for pages in (slow, read):
        assert order_candidates(pages, QueryContext(query))[0].hit.url == notes.url


def test_a_site_named_after_the_subject_is_not_called_official():
    from engine import sources
    from engine.models import Candidate
    from engine.rank import order_candidates
    query = "How tall is Mount Fern?"
    article, fans = Hit("https://en.wikipedia.org/wiki/Mount_Fern", "Mount Fern"), Hit("https://mount-fern.org/height/", "Mount Fern height")
    sources._keep(query, [article, fans])
    texts = {article: "Mount Fern is a mountain in Alderland. Its height is 4,120 m above the sea, measured in 2020. " * 12,
             fans: "Climbers love Mount Fern. How tall is it? The top stands 4,120 m high, and tours start every May. " * 12}
    pages = [Candidate(hit, Document(hit.url, 200, hit.title, None, (Slice("s-1", "section", hit.title, (hit.title,), texts[hit]),))) for hit in (fans, article)]
    first, *rest = order_candidates(pages, QueryContext(query))
    assert first.hit.url == article.url and all(item.trust < 0.8 for item in rest)


def test_a_job_gets_the_page_that_holds_its_facts():
    from engine.rank import _job_score
    limits = Hit("https://docs.fern.test/jobs/limits", "Fern Jobs limits")
    assert _job_score(limits, "Memory 128 MB to 10 GB. Time 15 minutes. 1,000 requests per second. 30 days.", "engineering") > 0
    assert _job_score(limits, "This page links to our limits.", "engineering") < 0
    assert _job_score(Hit("https://fern.test/blog/category/jobs/page/10/", "Fern Jobs"), "", "security") < 0
