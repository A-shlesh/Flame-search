"""Public registers, with small made-up lists. No test here uses the internet."""

import asyncio

import httpx
import pytest

from engine import registers
from engine.registers import Registers, issuer

FILINGS = {
    "form": ["10-Q", "10-K", "10-K", "8-K"],
    "accessionNumber": ["1-23-4", "1-23-3", "1-22-2", "1-22-1"],
    "filingDate": ["2023-08-01", "2023-02-20", "2022-02-20", "2022-01-05"],
    "reportDate": ["2023-06-30", "2022-12-31", "2021-12-31", "2022-01-05"],
    "primaryDocument": ["q2.htm", "larch22.htm", "larch21.htm", "news.htm"],
}


def laureate(name, city, motivation, year="1950", gender="female", born="1900-05-01"):
    return {
        "knownName": {"en": name}, "fileName": name.split()[-1].lower(), "gender": gender,
        "birth": {"date": born, "place": {"city": {"en": city}}}, "wikipedia": {"english": f"https://en.wikipedia.org/wiki/{name.replace(' ', '_')}"},
        "nobelPrizes": [{"awardYear": year, "category": {"en": "Physics"}, "motivation": {"en": motivation}}],
    }


GRANTED = """GRANTED & NOTED LIST
22-77 # CFX ALDER V. BEACON CO.
Court: USCA-1 Granted: 6/30/22
Result: AFFIRMED – Opinion also for Elder, Inc., et al. v. Dept. of Dunes, et al., No. 22-81 - Affirmed.
22-90 * CFY GORSE V. HEATH
Court: USCA-2 Granted: 7/1/22"""
CENSUS = "https://www.census.gov/data/tables/"

TEXTS = {
    "/orders/22grantednotedlist.pdf": GRANTED,
    "/data/tables/2020/dec/2020-apportionment-data.html": '<a href="https://www2.census.gov/x-table01.xlsx">x</a> <a href="https://www2.census.gov/x-table01.pdf">PDF</a>',
    "/rfc-index.txt": """
0901 The Moss Protocol. A. Fern. May 1990. (Obsoleted by RFC9102) (Status: PROPOSED STANDARD)

9102 The Moss Protocol. A. Fern. May 2022. (Status: PROPOSED STANDARD)

9103 Glow Signal Exchange (GSX) over Moss. A. Fern. June 2022. (Status: PROPOSED STANDARD)

9104 Musings on TLS. A. Fern. June 2022. (Status: INFORMATIONAL)

9105 The Bark Exchange Notation (JSON) Text Format. A. Fern. June 2022. (Status: INTERNET STANDARD)

9106 JSON Leaves. A. Fern. June 2022. (Status: INTERNET STANDARD)
""",
    "/assignments/http-status-codes/http-status-codes-1.csv": 'Value,Description,Reference\n499,Moss Too Wet,"[RFC 9107, Section 2]"\n',
    "/assignments/http-fields/field-names.csv": "Field Name,Status\nMoss-Age,permanent,,[RFC-ietf-moss-rfc9108bis-02: Moss],\n",
    "/opinions/slipopinion/22": """<td>22-77</td><td><a href='/opinions/22pdf/22-77_ab.pdf' target='_blank' title="Held.">Alder v. Beacon Co.</a></td>
        <td>21-5</td> <td><a href='/opinions/22pdf/21-5_cd.pdf' title="Held.">Cedar v. Dune</a></td>""",
}


@pytest.fixture(autouse=True)
def plain_text_for_pdfs(monkeypatch):
    monkeypatch.setattr(registers, "_pdf_text", bytes.decode)


def find(query, exhibit=False):
    row = '<tr><td>2</td><td><a href="/ix?doc=/Archives/larch_ex13.htm">x</a></td><td>EX-13</td></tr>' if exhibit else ""
    replies = {
        "/files/company_tickers.json": {
            "0": {"cik_str": 7, "ticker": "LRCH", "title": "LARCH CORP"},
            "1": {"cik_str": 8, "ticker": "LT", "title": "Larch Timber Inc."},
            "2": {"cik_str": 9, "ticker": "OAK", "title": "Oak Stores, Inc."},
        },
        "/submissions/CIK0000000007.json": {"filings": {"recent": FILINGS, "files": []}},
        "/submissions/CIK0000000008.json": {"filings": {"recent": FILINGS, "files": []}},
        "/2.1/laureates": {"laureates": [
            laureate("Ada Fern", "Oslo", "for the discovery of glowing moss"),
            laureate("Tom Oak", "Lima", "for the discovery of glowing moss", gender="male", born="1870-01-01"),
        ]},
        "/api/xbrl/companyconcept/CIK0000000009/us-gaap/Assets.json": {"units": {"USD": [
            {"form": "10-K", "end": "2022-01-29", "fy": 2021, "accn": "a"},
            {"form": "10-K", "end": "2022-01-29", "fy": 2022, "accn": "b"},
            {"form": "10-K", "end": "2023-01-28", "fy": 2022, "accn": "b"},
        ]}},
        "/submissions/CIK0000000009.json": {"filings": {"recent": {
            "form": ["10-K", "10-K"], "accessionNumber": ["9-23-1", "9-22-1"], "filingDate": ["2023-03-08", "2022-03-09"],
            "reportDate": ["2023-01-28", "2022-01-29"], "primaryDocument": ["oak23.htm", "oak22.htm"]}, "files": []}},
        "/api/peps.json": {"9001": {"title": "Removing rusty gates from the garden"}},
    }

    def handler(request):
        path = request.url.path
        if request.url.host == "en.wikipedia.org":
            asked = request.url.params["titles"]
            text = "The FernPhone is a line of telephones made by Larch Timber Inc. in Oslo." if asked == "FernPhone" else ""
            return httpx.Response(200, json={"query": {"pages": {"1": {"extract": text}}}})
        if path in replies:
            return httpx.Response(200, json=replies[path])
        if path.endswith("-index.htm"):
            return httpx.Response(200, text=f"<table>{row}</table>")
        if path in TEXTS:
            return httpx.Response(200, text=TEXTS[path])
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


def test_a_year_and_field_mean_the_prize_without_its_name():
    assert find("Which 1950 Physics laureate received one half individually?") == [
        "https://www.nobelprize.org/prizes/physics/1950/summary/"]


def test_a_described_laureate():
    assert find("Nobel glowing moss Lima born laureate birth") == [
        "https://www.nobelprize.org/prizes/physics/1950/oak/facts/", "https://en.wikipedia.org/wiki/Tom_Oak"]
    assert find("Nobel physics glowing moss woman laureate")[0].endswith("/fern/facts/")
    assert find("Nobel ceremony dinner menu") == []


def test_registries_and_proposals_by_title():
    assert find("IANA moss colour codes registry entry 7") == ["https://www.iana.org/assignments/moss/moss.xhtml"]
    assert find("accepted Python proposal removing rusty gates garden") == ["https://peps.python.org/pep-9001/"]
    assert find("IANA fern registry") == []


def test_a_fiscal_year_is_named_as_the_company_names_it():
    assert find("Oak Stores FY2022 total assets") == ["https://www.sec.gov/Archives/edgar/data/9/9231/oak23.htm"]
    assert find("Oak Stores fiscal 2021 net sales") == ["https://www.sec.gov/Archives/edgar/data/9/9221/oak22.htm"]


def test_figures_of_a_product_lead_to_the_annual_report_but_quarters_do_not():
    assert find("Larch wooden spoons net sales 2022") == [FOLDER + "1233/larch22.htm"]
    assert find("Larch second quarter 2022 net sales") == [] and find("larch tree growth 2022") == []


@pytest.mark.parametrize("query", ["Alder v. Beacon 2023 holding", "Supreme Court docket No. 22-77 holding"])
def test_a_recent_opinion_by_name_or_docket(query):
    assert find(query) == [
        "https://www.law.cornell.edu/supremecourt/text/22-77", "https://www.supremecourt.gov/opinions/22pdf/22-77_ab.pdf"]


def test_who_won_leads_to_the_whole_prize():
    assert find("Nobel Prize in Physics 1950 who shared which part") == [
        "https://www.nobelprize.org/prizes/physics/1950/summary/"]


@pytest.mark.parametrize(
    "query, number",
    [
        ("HTTP 499 status code", 9107), ("Moss-Age header HTTP", 9108), ("MOSS protocol frames over TCP", 9102),
        ("GSX over Moss protocol frames TCP", 9103), ("TCP fern header", None),
    ],
)
def test_the_standard_in_force_without_its_number(query, number):
    assert find(query) == ([f"https://www.rfc-editor.org/rfc/rfc{number}.html"] if number else [])


def test_the_filing_date_is_on_the_filings_own_page():
    index = FOLDER + "1233/1-23-3-index.htm"
    assert find("When did Larch file its fiscal 2022 Form 10-K?") == [index]
    assert find("When was Larch's 2022 annual report filed, and what were net sales?") == [index, FOLDER + "1233/larch22.htm"]


def test_a_product_leads_to_its_makers_report():
    assert find("How much FY2022 net sales came from the FernPhone?") == [
        "https://www.sec.gov/Archives/edgar/data/8/1233/larch22.htm"]
    assert find("How much revenue did the film Gorse make in 2022?") == []  # not a question about accounts
    assert find("How much FY2022 net sales came from the MossPhone?") == []


def docket(number):
    return f"https://www.supremecourt.gov/docket/docketfiles/html/public/{number}.html"


@pytest.mark.parametrize(
    "query, number",
    [
        ("Who wrote the Court's opinion in Alder in 2023?", "22-77"),  # a case named by one side
        ("Which appeals court heard Elder v. Department of Dunes in 2023?", "22-81"),  # decided with another
        ("Who dissented in Alder in 2023?", "22-77"),
        ("On what date did the Court affirm Alder in 2023?", "22-77"),
        ("When was Gorse v. Heath argued in 2023?", "22-90"),  # no opinion yet
    ],
)
def test_the_steps_of_a_case_are_on_its_docket(query, number):
    assert find(query) == [docket(number)]


def test_what_an_opinion_says_is_not_on_the_docket():
    assert find("Who wrote the opinion in Alder v. Beacon in 2023, and why?")[1:] == [
        "https://www.law.cornell.edu/supremecourt/text/22-77", "https://www.supremecourt.gov/opinions/22pdf/22-77_ab.pdf"]


def test_seats_in_the_house():
    table, counts = CENSUS + "time-series/dec/apportionment-data-text.html", "https://www2.census.gov/x-table01.pdf"
    assert find("How many House seats did Fernland gain after the 2020 census?") == [table]
    assert find("Fernland population used for the 2020 census apportionment of House seats") == [counts, table]
    assert find("How many House seats did the Moss Party win in 2022?") == []


def test_the_youngest_and_the_oldest():
    assert find("Who is the youngest Nobel winner ever?")[0].endswith("/fern/facts/")
    assert find("Who is the oldest Nobel physics winner, and when was he born?")[0].endswith("/oak/facts/")


def test_the_main_standard_of_a_format():
    assert find("Is a trailing comma valid JSON?") == ["https://www.rfc-editor.org/rfc/rfc9105.html"]
    assert find("Is a trailing comma allowed in the JSON files of Fern?") == []  # that program's own rules
