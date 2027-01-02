"""Known addresses, registers and the web search. No test here uses the internet."""

import asyncio

import httpx
import pytest

from engine.models import EngineError, Hit
from engine.sources import WithSources, _without_extras, in_english, known_pages


# --- known addresses ---


@pytest.mark.parametrize(
    "query, url",
    [
        ("RFC 7231 safe methods", "https://www.rfc-editor.org/rfc/rfc7231.html"),
        ("what does PEP 8 say about tabs", "https://peps.python.org/pep-0008/"),
        ("arXiv 1706.03762 abstract", "https://arxiv.org/abs/1706.03762"),
        ("Roe v. Wade 410 U.S. 113 (1973)", "https://www.law.cornell.edu/supremecourt/text/410/113"),
        ("Roe v. Wade, 410 U. S. 113", "https://static.case.law/us/410/html/0113-01.html"),
        ("Alder v. Beacon, 334 F. Supp. 2d 1303", "https://static.case.law/f-supp-2d/334/html/1303-01.html"),
        ("Alder v. Beacon, 12 F.3d 34 (2d Cir. 1993)", "https://static.case.law/f3d/12/html/0034-01.html"),
        ("42 U.S.C. § 1983", "https://www.law.cornell.edu/uscode/text/42/1983"),
        ("21 CFR 101.9 serving size", "https://www.law.cornell.edu/cfr/text/21/101.9"),
    ],
)
def test_a_number_leads_to_its_public_address(query, url):
    assert url in [hit.url for hit in known_pages(query)]


def test_a_case_page_is_titled_with_its_name_and_plain_text_has_no_address():
    assert known_pages("does Alder v. Beacon, 12 F.3d 34 help")[0].title == "Alder v. Beacon, 12 F.3d 34"
    assert known_pages("12 ferries leave at 9.30 for 34 dollars") == ()


# --- what kind of question ---


# --- releases ---


# --- everything together ---


class Web:
    def __init__(self, *hits, error=None):
        self.hits, self.error, self.asked = list(hits), error, []

    async def search(self, query, limit, max_age_days, sites=()):
        self.asked.append((query, *sites))
        if self.error:
            raise self.error
        return self.hits

    async def aclose(self):
        pass


def run(web, *queries, reply=lambda request: httpx.Response(404)):
    seen = []

    def handler(request):
        if request.url.host in ("www.sec.gov", "api.nobelprize.org", "www.rfc-editor.org", "www.supremecourt.gov") and request.method == "GET":
            return httpx.Response(404)  # lists the registers read ahead of time
        seen.append(request)
        return reply(request)

    async def main():
        provider = WithSources(web, httpx.MockTransport(handler))
        try:
            return [await provider.search(query, 20, None) for query in queries]
        finally:
            await provider.aclose()

    return asyncio.run(main()), seen


def wiki(intros, search=()):
    """A small encyclopedia: titles with their first paragraph."""
    def reply(request):
        if request.url.host != "en.wikipedia.org":
            return httpx.Response(404)
        if request.method == "HEAD":
            title = request.url.path.rsplit("/", 1)[1].replace("_", " ")
            return httpx.Response(200 if title in intros else 404)
        asked = request.url.params.get("titles", "").split("|")
        pages = {str(i): {"title": t, "pageid": i, "extract": intros[t]} for i, t in enumerate(asked) if t in intros}
        return httpx.Response(200, json={"query": {
            "pages": pages or {"-1": {"title": "x"}}, "search": [{"title": t, "snippet": intros[t]} for t in search]}})

    return reply


BRIDGE = {
    "Fern Bridge": "The Fern Bridge is a bridge. It was designed by Ada B. Fernley. The chief engineer was Tom Reed.",
    "Ada B. Fernley": "Ada B. Fernley (3 May 1802 – 9 June 1880) was an engineer.",
    "Tom Reed": "Tom Reed (1840 – 1901) was an engineer.",
}


def test_raw_data_addresses_are_never_candidates():
    web = Web(Hit("https://wiki.test/api/rest_v1/page/Fern", "Fern"), Hit("https://a.test/", "Fern"))
    (hits,), _ = run(web, "Fern database connection pool")
    assert [hit.url for hit in hits] == ["https://a.test/"]


def test_other_questions_ask_the_web_only():
    _, seen = run(Web(Hit("https://a.test/", "A")), "Fern database connection pool")
    assert seen == []


def test_a_failed_web_search_still_gives_the_known_page():
    down = EngineError("internal", "down")
    web = Web(error=down)
    (hits,), _ = run(web, "RFC 7231 safe methods", reply=lambda request: httpx.Response(200))
    assert [hit.title for hit in hits] == ["RFC 7231"] and web.asked == []
    with pytest.raises(EngineError):
        run(Web(error=down), "Fern database connection pool")


def test_an_archived_copy_leads_to_the_live_page():
    copy = Hit("https://archive.test/web/20250101000000/https://fern.test/news", "Fern news")
    (hits,), _ = run(Web(copy), "Fern database connection pool")
    assert [hit.url for hit in hits] == [copy.url, "https://fern.test/news"]


# --- seasons and translations ---


# --- two releases, and what a company says ---


def test_addresses_in_english():
    assert in_english("https://fern.test/vi/news/1/") == ["https://fern.test/en/news/1/", "https://fern.test/news/1/"]
    assert in_english("https://docs.fern.test/us_en/pump/")[0] == "https://docs.fern.test/pump/"
    assert in_english("https://fern.test/en/news/") == in_english("https://fern.test/news/") == []


def test_a_translated_page_is_replaced_if_the_english_one_exists():
    def reply(request):
        return httpx.Response(200 if request.url.path == "/en/news" else 404)

    web = Web(Hit("https://fern.test/vi/news", "Tin"), Hit("https://fern.test/ja/only", "x"))
    (hits,), _ = run(web, "Fern database news", reply=reply)
    assert [hit.url for hit in hits] == ["https://fern.test/en/news", "https://fern.test/ja/only"]


@pytest.mark.parametrize("query, name", [
    ("What was Fernwick's FY2023 operating income?", "FERNWICK INC"),
    ("How much gross margin did Fernwick report in FY2023?", "FERNWICK INC"),
    ("Per Oak Harbor Corporation's FY2021 Form 10-K, what were total assets?", "OAK HARBOR CORP"),
    ("Which team had the highest revenue in 2022?", None),
])
def test_company_is_found_in_a_full_question(query, name):
    from engine.registers import _company

    companies = [{"title": t, "ticker": t[:4]} for t in ("FERNWICK INC", "OAK HARBOR CORP", "TEAM INC")]
    found = _company(query, companies)
    assert (found or {}).get("title") == name


def test_an_address_loses_only_what_does_not_change_the_page():
    assert _without_extras("https://a.test/x?hl=en") == "https://a.test/x"
    assert _without_extras("https://a.test/x?id=7&utm_source=mail#part") == "https://a.test/x?id=7#part"
    assert _without_extras("https://a.test/x?id=7") == "https://a.test/x?id=7"


def test_only_the_encyclopedia_is_told_which_project_asks():
    asked = {}

    def reply(request):
        asked[request.url.host] = request.headers["user-agent"]
        return httpx.Response(404)

    class Fern:
        async def search(self, *_):
            return [Hit("https://www.fern.org/", "Fern")]

        async def aclose(self):
            pass

    async def run():
        provider = WithSources(Fern(), httpx.MockTransport(reply))
        await provider.search("RFC 9999 and fern", 5, None)
        await provider.aclose()

    asyncio.run(run())
    assert "github.com" in asked["www.wikidata.org"] and "github.com" not in asked["www.rfc-editor.org"]
