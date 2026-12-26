"""Public registers, with small made-up lists. No test here uses the internet."""

import asyncio

import httpx
import pytest

from engine.registers import Registers, issuer

FILINGS = {
    "form": ["10-Q", "10-K", "10-K", "8-K"],
    "accessionNumber": ["1-23-4", "1-23-3", "1-22-2", "1-22-1"],
    "filingDate": ["2023-08-01", "2023-02-20", "2022-02-20", "2022-01-05"],
    "reportDate": ["2023-06-30", "2022-12-31", "2021-12-31", "2022-01-05"],
    "primaryDocument": ["q2.htm", "larch22.htm", "larch21.htm", "news.htm"],
}


def laureate(name, city, motivation, year="1950", gender="female"):
    return {
        "knownName": {"en": name}, "fileName": name.split()[-1].lower(), "gender": gender,
        "birth": {"place": {"city": {"en": city}}}, "wikipedia": {"english": f"https://en.wikipedia.org/wiki/{name.replace(' ', '_')}"},
        "nobelPrizes": [{"awardYear": year, "category": {"en": "Physics"}, "motivation": {"en": motivation}}],
    }


def find(query, exhibit=False):
    row = '<tr><td>2</td><td><a href="/ix?doc=/Archives/larch_ex13.htm">x</a></td><td>EX-13</td></tr>' if exhibit else ""
    replies = {
        "/files/company_tickers.json": {
            "0": {"cik_str": 7, "ticker": "LRCH", "title": "LARCH CORP"},
            "1": {"cik_str": 8, "ticker": "LT", "title": "Larch Timber Inc."},
        },
        "/submissions/CIK0000000007.json": {"filings": {"recent": FILINGS, "files": []}},
        "/2.1/laureates": {"laureates": [
            laureate("Ada Fern", "Oslo", "for the discovery of glowing moss"),
            laureate("Tom Oak", "Lima", "for the discovery of glowing moss", gender="male"),
        ]},
        "/api/peps.json": {"9001": {"title": "Removing rusty gates from the garden"}},
    }

    def handler(request):
        path = request.url.path
        if path in replies:
            return httpx.Response(200, json=replies[path])
        if path.endswith("-index.htm"):
            return httpx.Response(200, text=f"<table>{row}</table>")
        if path == "/protocols":
            return httpx.Response(200, text='<a href="/assignments/moss/moss.xhtml#a">Moss Colour Codes</a>')
        return httpx.Response(404)

    async def main():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return [hit.url for hit in await Registers(client).find(query)]

    return asyncio.run(main())


FOLDER = "https://www.sec.gov/Archives/edgar/data/7/"


@pytest.mark.parametrize(
    "query, url",
    [
        ("Larch Corporation FY2022 Form 10-K total assets", FOLDER + "1233/larch22.htm"),
        ("Larch annual report December 31, 2022 and December 31, 2021", FOLDER + "1233/larch22.htm"),
        ("LRCH 2021 annual report", FOLDER + "1222/larch21.htm"),
    ],
)
def test_the_annual_report_of_that_company_and_period(query, url):
    assert find(query) == [url]


def test_statements_in_an_exhibit_and_unknown_companies():
    assert find("Larch 2022 annual report", exhibit=True) == ["https://www.sec.gov/Archives/larch_ex13.htm"]
    assert find("Birch 2022 annual report") == [] and find("Larch 1999 annual report") == []
    assert issuer("The Larch Company's FY2022 10-K") == ["larch"]


def test_a_described_laureate():
    assert find("Nobel glowing moss Lima born laureate birth") == [
        "https://www.nobelprize.org/prizes/physics/1950/oak/facts/", "https://en.wikipedia.org/wiki/Tom_Oak"]
    assert find("Nobel physics glowing moss woman laureate")[0].endswith("/fern/facts/")
    assert find("Nobel ceremony dinner menu") == []


def test_registries_and_proposals_by_title():
    assert find("IANA moss colour codes registry entry 7") == ["https://www.iana.org/assignments/moss/moss.xhtml"]
    assert find("accepted Python proposal removing rusty gates garden") == ["https://peps.python.org/pep-9001/"]
    assert find("IANA fern registry") == []
