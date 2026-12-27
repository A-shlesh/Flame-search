"""Known addresses, the encyclopedia and release dates. No test here uses the internet."""

import asyncio

import httpx
import pytest

from engine.models import EngineError, Hit
from engine.sources import (
    absent_company, is_results_page, manual_sites, results_query, said_by, two_releases,
    _dates_event,
    _without_extras,
    is_own_site,
    Product, WithSources, as_of, asked_release, find_release, is_encyclopedic, in_english,
    known_pages, list_query, named_by_results, names, seasons,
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


def test_a_named_thing_leads_to_its_article_and_its_own_site():
    web = Web(Hit("https://a.test/", "A"), Hit("https://fernbridge.org/history", "History"))
    (hits,), _ = run(web, "Fern Bridge history", reply=wiki(BRIDGE))
    assert [hit.url for hit in hits] == ["https://en.wikipedia.org/wiki/Fern_Bridge", "https://fernbridge.org/history"]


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


# --- seasons and translations ---


@pytest.mark.parametrize(
    "query, title",
    [
        ("2015-16 Fern League table Oakham points", "2015–16 Fern League"),
        ("2012 Fern Cup season standings", "2012 Fern Cup season"),
        ("1998 Tour de Fern final standings", "1998 Tour de Fern"),
        ("Who came second in Fern Series 1's 2012 drivers' standings?", "2012 Fern Series 1 season"),
    ],
)
def test_season_titles(query, title):
    assert title in seasons(query)


def test_season_titles_need_a_question_about_the_table():
    assert seasons("2012 Fern Cup ticket prices") == [] and seasons("2012 Winter Olympics medal table") == []


def test_a_season_leads_to_its_article_and_the_series_own_results():
    own = Hit("https://www.fernleague.org/2015/table", "Table")
    web = Web(Hit("https://a.test/2015/table", "Fern League table"), own)
    (hits,), _ = run(web, "2015-16 Fern League table Oakham points", reply=wiki({"2015–16 Fern League": "x"}))
    assert hits[0].title == "2015–16 Fern League" and hits[1:] == [own]
    assert web.asked == [("2015-16 Fern League table official results",)]


@pytest.mark.parametrize("url, title, own", [
    ("https://www.fern1.org/results/2012", "2012 pilots' standings", True),
    ("https://www.fern1.org/results/2013", "2013 pilots' standings", False),
    ("https://www.fern1.org/2012/race-3", "Race 3 classification table", False),
    ("https://fern1fans.org/2012", "2012 standings", False),
])
def test_the_results_page_of_the_series_itself(url, title, own):
    for query in ("Who came third in the 2012 F1 standings?", "third place in Fern 1's 2012 standings"):
        assert is_results_page(Hit(url, title), query) is own
    assert not is_results_page(Hit(url, title), "how tall is the Fern Tower")


# --- two releases, and what a company says ---


def test_two_releases_are_told_from_other_questions():
    assert two_releases("Did Fernlang 3.2.0 arrive 52 weeks after 3.1.0?") == ("Fernlang", "3.2.0", "3.1.0")
    assert two_releases("How many days between Fernlang 3.1 and Fernlang 3.2?") == ("Fernlang", "3.1", "3.2")
    assert two_releases("Is Fernlang 3.2 faster than 3.1?") is None
    assert two_releases("When was Fernlang 3.2 released?") is None


def test_both_release_pages_are_found_and_a_missing_one_by_its_address():
    first = Hit("https://fernlang.org/release/fernlang-310", "Fernlang 3.1.0")
    trial = Hit("https://fernlang.org/release/fernlang-320rc1", "Fernlang 3.2.0rc1")
    web = Web(trial, Hit("https://a.test/fernlang-320", "Fernlang 3.2.0"), first)
    there = lambda request: httpx.Response(200 if request.url.path == "/release/fernlang-320" else 404)
    (hits,), _ = run(web, "How many days passed between Fernlang 3.1.0 and 3.2.0?", reply=there)
    assert [hit.url for hit in hits] == [first.url, "https://fernlang.org/release/fernlang-320"]
    assert [query for query, *_ in web.asked] == ["Fernlang 3.1.0 release date", "Fernlang 3.2.0 release date"]


def test_whose_words_are_asked_for():
    assert said_by("Does Fern say locks are enough?") == ("fern", "locks are enough?")
    assert said_by("According to Fern, are locks enough?") == ("fern", "are locks enough?")
    assert said_by("Does a lock say when it is open?")[0] == ""


def test_a_companys_words_are_looked_up_in_its_documentation():
    web = Web(Hit("https://www.fern.test/blog/locks", "Locks"))
    run(web, "Does Fern say locks are enough?")
    query, *sites = web.asked[-1]
    assert query == "locks are enough?" and "docs.fern.test" in sites
    assert manual_sites("fern", [Hit("https://fern.github.io/x", "X")])[0] == "docs.fern.com"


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


def test_a_busy_encyclopedia_still_gives_the_person_from_the_articles_source():
    pages = {
        "Fern Bridge": "{{Infobox|a={{b}}}}The ''Fern Bridge'' was designed by [[Ada B. Fernley]].<ref>x</ref>",
        "Ada B. Fernley": "''Ada B. Fernley'' (3 May 1802 – 9 June 1880) was an engineer.",
    }

    def reply(request):
        if request.url.path == "/w/index.php":
            title = request.url.params["title"]
            return httpx.Response(200, text=pages[title]) if title in pages else httpx.Response(404)
        return httpx.Response(429, headers={"Retry-After": "20"})

    web = Web()
    (hits,), _ = run(web, "birth year of the designer of the Fern Bridge", reply=reply)
    assert hits[0].title == "Ada B. Fernley" and web.asked == []


def test_a_question_about_the_thing_opens_its_own_article_first():
    web = Web()
    (hits, person), _ = run(
        web, "Fern Bridge original designer", "birth year of the Fern Bridge designer", reply=wiki(BRIDGE, ["Fern Bridge"])
    )
    assert [hit.title for hit in hits] == ["Fern Bridge", "Ada B. Fernley"]
    assert person[0].title == "Ada B. Fernley"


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


def test_only_the_encyclopedia_is_told_which_project_asks():
    _, seen = run(Web(), "Fern Bridge history", "newest Fern release as of March 1 2025", reply=wiki(BRIDGE))
    for request in seen:
        assert ("github.com" in request.headers["User-Agent"]) == request.url.host.endswith(("wikipedia.org", "wikidata.org"))


def test_a_company_without_a_page_of_its_own_is_noticed():
    blog = [Hit("https://blog.test/fern-fees", "Fern fees")]
    question = "What does Fernpay charge for a card payment?"
    assert absent_company(question, blog) == "fernpay"
    assert not absent_company(question, [*blog, Hit("https://www.fernpay.com/pricing", "Pricing")])
    assert not absent_company("When was Fernpay founded?", blog + [Hit("https://fernpay.com/", "Fernpay")])


@pytest.mark.parametrize("url, own", [
    ("https://www.ferntower.org/history", True), ("https://ferntower.org.uk/", True), ("https://theferntowers.com/", True),
    ("https://ferntowertickets.com/", False), ("https://blog.test/fern-tower", False),
])
def test_the_subjects_own_site_is_told_from_shops_and_blogs(url, own):
    assert is_own_site(url, "When did Fern Tower open?") == own


def test_the_page_that_dates_the_event_is_preferred():
    question = "Fern Tower dedication year Harbour Park Service history"
    says = Hit("https://hps.test/a", "Fern Tower", "It was dedicated by the mayor on October 28, 1886.")
    other = Hit("https://hps.test/b", "Fern Tower", "In 1933 the tower was given to the service.")
    assert _dates_event(says, question) > _dates_event(other, question)


def test_an_address_loses_only_what_does_not_change_the_page():
    assert _without_extras("https://a.test/x?hl=en") == "https://a.test/x"
    assert _without_extras("https://a.test/x?id=7&utm_source=mail#part") == "https://a.test/x?id=7#part"
    assert _without_extras("https://a.test/x?id=7") == "https://a.test/x?id=7"


def test_long_term_support_is_judged_on_the_asked_day():
    from engine.sources import Product, find_release
    series = ({"name": "24", "releaseDate": "2025-05-06", "isLts": True, "ltsFrom": "2025-10-28"},
              {"name": "22", "releaseDate": "2024-04-24", "isLts": True, "ltsFrom": "2024-10-29"},
              {"name": "20", "releaseDate": "2023-04-18", "isLts": True, "ltsFrom": "2023-10-24"})
    product = Product("Fern", "fern.test", series)
    assert find_release("newest Fern LTS release as of June 1 2025", product, []).version == "22"
    assert find_release("previous to newest Fern LTS release as of June 1 2025", product, []).version == "20"


def test_series_start_with_their_first_stable_version():
    from engine.sources import _series

    def claim(version, day):
        return {"mainsnak": {"datavalue": {"value": version}}, "qualifiers": {"P577": [{"datavalue": {"value": {"time": f"+{day}T00:00:00Z"}}}]}}

    claims = [claim("5.7", "2031-11-22"), claim("5.7.2", "2032-01-08"), claim("5.8 beta", "2032-01-29"), claim("5.8.0", "2032-02-28"), claim("6", "2033-00-00")]
    assert {item["name"]: item["releaseDate"] for item in _series(claims, False)} == {"5.7": "2031-11-22", "5.8": "2032-02-28"}
    assert _series([claim("6.0.0", "2033-01-02"), claim("6.1", "2033-03-02")], True) == ({"name": "6", "releaseDate": "2033-01-02"},)


def test_a_releases_own_page_is_known_at_each_of_its_addresses():
    from engine import sources
    sources._official["fern 4.2"] = {"https://docs.fern.test/en/4.2/releases/4.2/"}
    assert sources.is_official_page("https://docs.fern.test/en/stable/releases/4.2", "fern 4.2")
    assert not sources.is_official_page("https://docs.fern.test/en/4.2/releases/5.0/", "fern 4.2")
    assert not sources.is_official_page("https://mirror.test/en/4.2/releases/4.2/", "fern 4.2")


def test_a_numbered_name_is_looked_up_with_its_number():
    from engine.sources import _titles
    assert _titles("Fernship 11 launch date mission history")[0] == "Fernship 11"
    assert "Fern 3" not in _titles("newest Fern 3 release as of March 1 2025")
