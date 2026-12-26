"""Known addresses, the encyclopedia and release dates. No test here uses the internet."""

import asyncio

import httpx
import pytest

from engine.models import EngineError, Hit
from engine.sources import (
    Encyclopedia, Product, WithSources, as_of, asked_release, find_release, is_encyclopedic, known_pages,
    list_query, named_by_results, names,
)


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


@pytest.mark.parametrize(
    "query, expected",
    [
        ("Mount Fern height history", True),
        ("2010 Winter Olympics medal table", True),
        ("Alder v. Beacon opinion birth certificate", False),
        ("Fern Corp annual report history", False),
        ("Fern database connection pool", False),
    ],
)
def test_encyclopedia_questions(query, expected):
    assert is_encyclopedic(query) is expected


def test_names_keep_years_initials_and_small_words():
    assert names("2018 FIFA World Cup standings") == ["2018 FIFA World Cup"]
    assert names("the Musée d'Orsay opening") == ["Musée d'Orsay"]
    assert names("bridge by John A. Roebling") == ["John A. Roebling"]


def test_a_name_most_results_mention_is_a_candidate():
    hits = [Hit(f"https://{i}.test/", title) for i, title in enumerate(
        ("Ada Fernley - Biography", "Ada Fernley | History", "Who was Ada Fernley", "Red Harbour Bridge"))]
    assert named_by_results("engineer of the Red Harbour Bridge", hits) == ["Ada Fernley"]


# --- releases ---


def test_release_from_result_titles_respects_the_day():
    query = "previous to newest Fern 3.x release as of June 1, 2025"
    titles = ("Fern Release 3.51.0 On 2025-07-01", "Fern Release 3.50.0 On 2025-05-29", "Fern Release 3.49.2 On 2025-05-07")
    hits = [Hit("https://fern.test/", title) for title in titles]
    release = find_release(query, Product("Fern", "fern.test", ()), hits)
    assert as_of(query) == "2025-06-01"
    assert (release.name, release.version) == ("Fern", "3.49") and asked_release(query) == release
    assert find_release(query, Product("Fern", "fern.test", ()), hits[:2]).version == "3.49"


def test_unknown_products_get_a_search_for_the_list_of_releases():
    assert list_query("newest Fern release as of March 1, 2025") == "Fern official release notes list of all releases"
    assert list_query("Fern opening hours") is None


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
        if request.url.host in ("www.sec.gov", "api.nobelprize.org"):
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


def test_a_named_thing_leads_to_its_article_without_a_paid_search():
    web = Web(Hit("https://a.test/", "A"))
    (hits,), _ = run(web, "Fern Bridge history", reply=wiki(BRIDGE))
    assert [hit.url for hit in hits] == ["https://en.wikipedia.org/wiki/Fern_Bridge"] and web.asked == []


def test_a_description_leads_to_the_person_and_only_the_query_is_sent():
    web = Web()
    questions = ("birth year of the designer of the Fern Bridge",) * 2
    (hits, again), seen = run(web, *questions, reply=wiki(BRIDGE, ["Fern Bridge"]))
    assert hits[0].title == "Ada B. Fernley" and again == hits and web.asked == []
    assert len(seen) == 2 and all("@" not in request.headers["User-Agent"] for request in seen)


def test_the_most_of_its_kind_must_say_so_itself():
    rivers = {
        "Red River": "The Red River is the second-longest river in Fernland, after the Blue River.",
        "Blue River": "The Blue River is the longest river in Fernland.",
    }
    web = Web()
    (hits,), _ = run(web, "longest river in Fernland", reply=wiki(rivers, ["Red River"]))
    assert hits[0].title == "Blue River" and web.asked == []
    run(web, "longest river in Oakland", reply=wiki(rivers, ["Red River"]))
    assert len(web.asked) == 1


def test_a_busy_encyclopedia_is_left_alone_and_the_web_search_steps_in():
    def reply(request):
        return httpx.Response(429, headers={"Retry-After": "20"})

    web = Web(Hit("https://a.test/", "A"))
    (first, second), seen = run(web, "designer of the Fern Bridge", "designer of the Oak Bridge", reply=reply)
    searches = [request for request in seen if request.url.path == "/w/api.php"]
    assert len(searches) == 1 and len(web.asked) == 2
    assert [hit.url for hit in first] == ["https://en.wikipedia.org/wiki/Fern_Bridge", "https://a.test/"]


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


def test_newest_question_searches_the_projects_own_site_for_that_very_release():
    def release(name, day, lts=False):
        link = f"https://docs.fern.test/en/{name}/releases/{name}.7/"
        return {"name": name, "releaseDate": day, "isLts": lts, "latest": {"name": f"{name}.7", "link": link}}

    product = {
        "links": {"releasePolicy": "https://www.fern.test/download"},
        "releases": [
            release("6.2", "2027-04-01", True), release("5.2", "2025-04-02", True),
            release("5.1", "2024-08-07"), release("4.2", "2023-04-03", True),
        ],
    }

    def reply(request):
        found = request.url.path == "/api/v1/products/fern/"
        return httpx.Response(200, json={"result": product}) if found else httpx.Response(404)

    web = Web()
    questions = ("Fern latest LTS series as of May 1, 2025", "Fern previous to latest LTS series as of May 1, 2025")
    pages, _ = run(web, *questions, reply=reply)
    assert web.asked == [
        ("Fern 5.2 released April 2025 announcement", "fern.test"),
        ("Fern 4.2 released April 2023 announcement", "fern.test"),
    ]
    assert [found[0].url for found in pages] == [
        "https://docs.fern.test/en/5.2/releases/5.2/", "https://docs.fern.test/en/4.2/releases/4.2/"]


def test_an_archived_copy_leads_to_the_live_page():
    copy = Hit("https://archive.test/web/20250101000000/https://fern.test/news", "Fern news")
    (hits,), _ = run(Web(copy), "Fern database connection pool")
    assert [hit.url for hit in hits] == [copy.url, "https://fern.test/news"]
