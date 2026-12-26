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
