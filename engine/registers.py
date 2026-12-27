"""Free public registers that lead straight to an original page, so no paid search is needed.

    hits = await Registers(client).find(query)

Company filings (SEC), Supreme Court cases, House seats (Census Bureau), Nobel prizes, internet standards,
IANA registries and Python proposals. The lists are read whole and searched here, so the query itself is
not sent to them. Only the name of a product goes out, to the encyclopedia, to learn who makes it.
"""

from __future__ import annotations

import asyncio
import csv
import html
import importlib.util
import io
import math
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from datetime import date
from urllib.parse import quote, unquote, urljoin

import httpx
import pypdfium2

from .extract import parse_date
from .models import Hit

# httpcore looks for this optional package at every lock. Where it isn't installed, that search of
# the disk took a quarter of the processor time with many pages open. This makes it fail at once.
if importlib.util.find_spec("sniffio") is None:
    sys.modules["sniffio"] = None

BROWSER = {"User-Agent": "Mozilla/5.0 (compatible; AgentSearch/0.1)"}
KEEP_S = 12 * 3600
LIST_S = 1.2  # how long to wait for a list that only adds a second page
FULL_DATE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|[A-Z][a-z]{2,8}\.? \d{1,2},? \d{4}|\d{1,2} [A-Z][a-z]{2,8} \d{4})\b")


def stamp(text: str) -> str | None:
    return parse_date(re.sub(r"(\w+) (\d{1,2}),? (\d{4})", r"\1 \2, \3", text))


def _words(text: str) -> list[str]:
    return [w[:-1] if len(w) > 3 and w.endswith("s") and w[-2] != "s" else w for w in re.findall(r"\w+", text.lower())]


class Registers:
    def __init__(self, client: httpx.AsyncClient):
        self._client = client
        self._kept: dict[str, tuple[float, object]] = {}
        self._reading: dict[str, asyncio.Task] = {}
        self._ready: asyncio.Task | None = None

    async def find(self, query: str) -> list[Hit]:
        """Pages the query clearly means, best first, or none. Never raises."""
        self.warm()
        for asks, look_up in (
            (FIGURE, self._filings), (CASE, self._opinions), (COURT, self._opinions),
            (HOUSE, self._house_seats), (NOBEL, self._laureates), (IANA, self._registries),
            (PROPOSAL, self._proposals), (PROTOCOL, self._standards), (LIFE_DATES, self._named_laureate),
        ):
            if asks.search(query):
                try:
                    if found := await look_up(query):
                        return found
                except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError):
                    pass
        return []

    def warm(self) -> None:
        """Start reading the long lists, so that questions don't wait for them."""
        if not self._ready:
            self._ready = asyncio.create_task(self._get_ready())

    async def aclose(self) -> None:
        for task in filter(None, (self._ready, *self._reading.values())):
            task.cancel()

    async def _get_ready(self) -> None:
        await asyncio.gather(
            self._companies(), self._people(), self._rfc_list(), *map(self._cases, _terms([])[:WARM_TERMS]),
            return_exceptions=True,
        )

    async def _read(self, url: str, parse: Callable[[httpx.Response], object]):
        """One page or list, kept for hours. A question that gives up doesn't stop the reading."""
        kept = self._kept.get(url)
        if kept and time.monotonic() - kept[0] < KEEP_S:
            return kept[1]
        if url not in self._reading:
            task = self._reading[url] = asyncio.create_task(self._fetch(url, parse))
            task.add_done_callback(lambda done: self._finished(url, done))
        return await asyncio.shield(self._reading[url])

    def _finished(self, url: str, task: asyncio.Task) -> None:
        self._reading.pop(url, None)
        if not task.cancelled():
            task.exception()  # seen, even if nobody waits for it any more

    async def _fetch(self, url: str, parse: Callable[[httpx.Response], object]):
        reply = await self._client.get(url, headers=BROWSER, timeout=5)
        reply.raise_for_status()
        found = await asyncio.to_thread(parse, reply)
        self._kept[url] = (time.monotonic(), found)
        if len(self._kept) > 200:
            del self._kept[next(iter(self._kept))]
        return found

    # --- annual reports ---

    def _companies(self):
        return self._read("https://www.sec.gov/files/company_tickers.json", lambda r: list(r.json().values()))

    async def _filings(self, query: str) -> list[Hit]:
        companies = await self._companies()
        if QUARTER.search(query):
            return []
        company = _company(query, companies) or await self._maker(query, companies)
        if not company:
            return []
        cik = f"{company['cik_str']:010}"
        about = await self._read(f"https://data.sec.gov/submissions/CIK{cik}.json", lambda r: r.json()["filings"])
        days = sorted(filter(None, map(stamp, FULL_DATE.findall(query))))
        years = re.findall(r"(?<!\d)(?:FY ?)?((?:19|20)\d{2})\b", query)
        years = years or [f"20{year}" for year in re.findall(r"\bFY ?(\d\d)\b", query, re.I)]
        if not (days or years):
            return []
        report = _annual_report(about["recent"], days, years)
        for part in about.get("files", []):
            if not report and part["filingFrom"][:4] <= str(int((days or years)[-1][:4]) + 1) and (
                part["filingTo"] >= (days or years)[-1]
            ):
                older = await self._read(f"https://data.sec.gov/submissions/{part['name']}", lambda r: r.json())
                report = _annual_report(older, days, years)
        if not days and any(period_ends_early(day) for day, form in zip(
            about["recent"]["reportDate"], about["recent"]["form"]) if form == "10-K"
        ):
            # A year that ends in January is named after either year, so ask how the company counts.
            named = await self._read(
                f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}/us-gaap/Assets.json",
                lambda r: _named_years(r.json()["units"]["USD"]),
            )
            report = _annual_report(about["recent"], [named.get(years[0], "")], years) or report
        if not report:
            return []
        number, filed, period, document = report
        folder = f"https://www.sec.gov/Archives/edgar/data/{company['cik_str']}/{number.replace('-', '')}/"
        index = f"{folder}{number}-index.htm"
        exhibit = await self._read(index, lambda r: _annual_exhibit(r.text))
        name = f"{company['title']} ({company['ticker']}) 10-K, period ended {period}"
        if FILED.search(query):  # the report itself doesn't say when it was filed
            return [Hit(index, f"{name}, filing details", date=filed),
                    *([Hit(folder + document, name, date=filed)] if AMOUNT.search(query) else [])]
        if exhibit:
            # The statements are in the annual report to shareholders, attached to the 10-K.
            return [Hit(urljoin(folder, exhibit), f"{name}, Exhibit 13", date=filed)]
        return [Hit(folder + document, name, date=filed)]

    async def _maker(self, query: str, companies: list[dict]) -> dict | None:
        """The company behind a product, for "How much FY2023 net sales came from the FernPhone?"."""
        product = _product(query)
        if not product or not ACCOUNTS.search(query):
            return None
        about = await self._read(
            "https://en.wikipedia.org/w/api.php?action=query&format=json&prop=extracts&exintro=1&explaintext=1"
            f"&exsentences=2&redirects=1&titles={quote(product)}",
            lambda r: " ".join(page.get("extract", "") for page in r.json()["query"]["pages"].values()),
        )
        return _made_by(about, companies)

    # --- the Supreme Court ---

    async def _opinions(self, query: str) -> list[Hit]:
        """A recent opinion by its name or docket number. Older ones have a citation with an address."""
        docket = re.search(r"\b(\d{2}-\d{1,4})\b", query)
        years = [int(year) for year in re.findall(r"\b(20\d{2})\b", query)]
        if docket and not years:
            years = [2001 + int(docket[1][:2])]  # numbered in one term, decided in that or the next
        lists = await asyncio.gather(*map(self._cases, _terms(years)))
        cases = [case for found in lists for case in found]
        sides = set(_words(CASE.search(query)[1] or "")) if CASE.search(query) else set()
        if not (sides or docket):  # "the Fern petition"
            sides = {w for name in re.findall(r"(?<!^)(?<![.?!] )\b[A-Z][\w-]+", query) for w in _words(name)} - COURT_WORDS
        fits = [c for c in cases if (docket and c[0] == docket[1]) or (sides and sides <= set(_words(c[1])))]
        fits = [c for c in fits if c[2]] or fits  # its own opinion before a case only heard or joined to another
        if len({c[0] for c in fits}) != 1:
            return []
        number, name, link = fits[0]
        steps = [Hit(f"https://www.supremecourt.gov/docket/docketfiles/html/public/{number}.html", f"{name}, No. {number}, docket")]
        if not link or STEPS.search(query) and not REASONS.search(query):
            return steps  # there is no opinion of its own, or the question isn't about what it says
        return [
            *(steps if STEPS.search(query) else []),
            Hit(f"https://www.law.cornell.edu/supremecourt/text/{number}", f"{name}, No. {number}"),
            Hit(urljoin("https://www.supremecourt.gov/", link), f"{name}, No. {number}"),
        ]

    async def _cases(self, term: int) -> list[tuple[str, str, str]]:
        """(docket number, name, link to the opinion or "") of the cases of one term. Never raises."""
        lists = await asyncio.gather(
            self._read(f"https://www.supremecourt.gov/opinions/slipopinion/{term % 100:02}", lambda r: _slips(r.text)),
            self._read(f"https://www.supremecourt.gov/orders/{term % 100:02}grantednotedlist.pdf", lambda r: _granted(_pdf_text(r.content))),
            return_exceptions=True,
        )
        return [case for found in lists if isinstance(found, list) for case in found]

    # --- seats in the House ---

    async def _house_seats(self, query: str) -> list[Hit]:
        """The Census Bureau's tables of the seats each state got: one of all censuses, after one with the counts if asked for them."""
        year = next((y for y in re.findall(r"\b((?:19|20)\d0)\b", query)), "")
        table = Hit("https://www.census.gov/data/tables/time-series/dec/apportionment-data-text.html",
                    "Historical apportionment data: seats of each state, by census")
        if not year or not re.search(r"\bpopulation\b", query, re.I):
            return [table]
        try:
            async with asyncio.timeout(LIST_S):  # if it takes longer, it is there for the next question
                page = f"https://www.census.gov/data/tables/{year}/dec/{year}-apportionment-data.html"
                counts = await self._read(page, lambda r: _first_table(r.text))
        except (httpx.HTTPError, TimeoutError):
            counts = None
        title = f"Apportionment population and number of representatives by state: {year} census"
        return [*([Hit(counts, title)] if counts else []), table]

    # --- Nobel prizes ---

    def _people(self):
        return self._read(
            "https://api.nobelprize.org/2.1/laureates?limit=1500&format=json",
            lambda r: _prizes(r.json()["laureates"]),
        )

    async def _laureates(self, query: str) -> list[Hit]:
        people = await self._people()
        if most := AGE_RECORD.search(query):
            return _by_age(query, people, youngest=most[1].lower() == "youngest")
        return _winners(query, people)

    async def prize_page(self, article: str) -> Hit | None:
        """The prize's own page on the laureate this encyclopedia article is about."""
        try:
            async with asyncio.timeout(0.5):  # the list is read when the server starts
                people = await self._people()
        except (TimeoutError, httpx.HTTPError, ValueError, KeyError, TypeError):
            return None
        title = unquote(article.rsplit("/", 1)[-1])
        person = next((p for p in people if p["article"] and unquote(p["article"].rsplit("/", 1)[-1]) == title), None)
        return next(iter(_winners(f"nobel {person['name']}", [person])), None) if person else None

    async def _named_laureate(self, query: str) -> list[Hit]:
        """The prize's own page on a laureate whose whole name is in a question about their life."""
        words = set(_words(query))
        fits = [person for person in await self._people() if len(person["own"]) > 1 and person["own"] <= words]
        return _winners(f"nobel {query}", fits) if len(fits) == 1 else []

    # --- registries and proposals ---

    async def _registries(self, query: str) -> list[Hit]:
        found = await self._read("https://www.iana.org/protocols", lambda r: _links(r.text, r"/assignments/"))
        return _best_title(query, found, "https://www.iana.org/")

    def _rfc_list(self):
        return self._read("https://www.rfc-editor.org/rfc-index.txt", _rfcs)

    async def _standards(self, query: str) -> list[Hit]:
        """The RFC that defines a status code, a header field or a protocol, if the query has no number."""
        number = None
        if re.search(r"\bHTTP\b", query):
            codes, fields = await asyncio.gather(
                self._read("https://www.iana.org/assignments/http-status-codes/http-status-codes-1.csv", _table),
                self._read("https://www.iana.org/assignments/http-fields/field-names.csv", _table),
            )
            number = _defined_in(query, codes, fields)
        if not number:
            standards = await self._rfc_list()
            number = _standard(query, standards) or (
                _main_standard(query, standards) if RULE.search(query) and not PROGRAM.search(query) else None)
        return [Hit(f"https://www.rfc-editor.org/rfc/rfc{number}.html", f"RFC {number}")] if number else []

    async def _proposals(self, query: str) -> list[Hit]:
        found = await self._read(
            "https://peps.python.org/api/peps.json",
            lambda r: [(p["title"], f"pep-{int(n):04}/") for n, p in r.json().items()],
        )
        return _best_title(query, found, "https://peps.python.org/")


# --- annual reports ---

FILING = re.compile(r"\bannual report|\b10[- ]?k\b", re.I)
AMOUNT = re.compile(
    r"\b(?:net sales|net income|net loss|revenues?|earnings"
    r"|operating (?:income|loss|margin)|segments?|total assets|liabilities|inventor(?:y|ies)|goodwill|cash flows?"
    r"|gross (?:margin|profit)|capital expenditures?|research and development|r&d|shares outstanding|dividends?)\b", re.I
)
FIGURE = re.compile(FILING.pattern + rf"|(?=.*(?:\bFY ?\d{{2}}|\b(?:19|20)\d{{2}}\b)).*{AMOUNT.pattern}", re.I)
FILED = re.compile(r"\b(?:when|dates?|day)\b.*\b(?:file|filed|filing|submit(?:ted)?)\b|\bfil(?:ed|ing) (?:date|day|on)\b", re.I)
ACCOUNTS = re.compile(r"\bFY ?\d{2}|\bfiscal\b|\bnet sales\b|\bsegments?\b|\b10-?K\b|\bannual report\b", re.I)  # of a company, not a film
QUARTER = re.compile(r"\b(?:first|second|third|fourth) quarter\b|\bQ[1-4]\b|\b10-?Q\b|\bquarterly\b", re.I)
LEGAL = frozenset("the a of company corporation corp inc co com plc ltd llc group holding new de ag nv sa".split())


SENTENCE = re.compile(r"^\W*(?:what|which|how|when|where|who|on|in|did|does|was|were|is|give|per|for|according)\b", re.I)
NOT_NAMES = frozenset("usd form fy million millions billion billions k sec us january february march april may june "
                      "july august september october november december".split())


def issuer(query: str) -> list[str]:
    """The words of the company's name: what stands before the year or the kind of report."""
    before = re.split(
        r"\bFY ?\d|\b(?:19|20)\d{2}\b|\b(?:annual|form|10-?k|fiscal)\b|['’]s\b", query, maxsplit=1, flags=re.I
    )[0]
    return [word for word in _words(before) if word not in LEGAL]


def _company(query: str, companies: list[dict]) -> dict | None:
    """The company with that name or ticker. The list starts with the largest ones."""
    asked = issuer(query)
    if not asked:
        return None
    if len(asked) == 1:
        named = next((c for c in companies if c["ticker"].lower() == asked[0]), None)
        if named and re.search(rf"\b{re.escape(named['ticker'])}\b", query):
            return named
    fits = [c for c in companies if set(asked) <= set(_words(c["title"]))]
    if not fits:  # "Fern widget net sales 2023", or a sentence: "What was Fern's revenue in 2023?"
        sentence = bool(SENTENCE.match(query))
        text = re.sub(SENTENCE.pattern, "", query, count=1, flags=re.I) if sentence else query
        capitals = {w for name in re.findall(r"\b[A-Z][\w&-]*", text) for w in _words(name)} - NOT_NAMES
        named = [(set(_words(c["title"])) - LEGAL, c) for c in companies]
        named = [(words, c) for words, c in named if words and words <= capitals and (sentence or asked[0] in words)]
        return max(named, key=lambda pair: len(pair[0]), default=(None, None))[1]
    return min(fits, key=lambda c: len(set(_words(c["title"])) - set(asked) - LEGAL), default=None)


def _product(query: str) -> str:
    """The first name in a question that is not its first word: "FernPhone", "fernCloud 5"."""
    text = re.sub(r"^\W*\w+", "", query)
    names = re.findall(r"\b(?:[A-Z][\w-]*|[a-z]+[A-Z]\w*)(?: (?:[A-Z][\w-]*|\d+\b(?!,)))*", text)
    return next((name for name in names if not re.match(r"FY ?\d", name) and not set(_words(name)) <= NOT_NAMES), "")


def _made_by(about: str, companies: list[dict]) -> dict | None:
    """The first company named as the maker or owner in the opening of an article."""
    owner = re.search(r"\b(?:by|subsidiary of|division of|part of|owned)\b(.*)", about, re.S)
    named = [(set(_words(c["title"])) - LEGAL, c) for c in companies] if owner else []
    for name in re.findall(r"[A-Z][\w&-]*(?:[ .]+[A-Z][\w&-]*)*", owner[1] if owner else ""):
        fits = [(words, c) for words, c in named if words and words <= set(_words(name))]
        if fits:
            return max(fits, key=lambda pair: len(pair[0]))[1]
    return None


def _annual_report(filings: dict, days: list[str], years: list[str]) -> tuple[str, str, str, str] | None:
    """(number, day filed, period, main document) of the 10-K for the asked day, else the asked year."""
    rows = [
        row for form, *row in zip(
            filings["form"], filings["accessionNumber"], filings["filingDate"], filings["reportDate"],
            filings["primaryDocument"],
        )
        if form in ("10-K", "10-K405") and row[3]
    ]
    if days:
        return next((tuple(row) for row in rows if row[2] == days[-1]), None)
    return next((tuple(row) for row in rows if row[2][:4] == years[0]), None)


def period_ends_early(day: str) -> bool:
    return day[5:7] in ("01", "02")


def _named_years(facts: list[dict]) -> dict[str, str]:
    """The company's own name for each fiscal year -> the day it ended."""
    ends: dict[str, tuple[str, str]] = {}
    for fact in facts:
        if fact.get("form") == "10-K" and fact["end"] > ends.get(fact["accn"], ("", ""))[0]:
            ends[fact["accn"]] = fact["end"], str(fact["fy"])
    return {year: end for end, year in ends.values()}


def _annual_exhibit(index: str) -> str | None:
    """The address of Exhibit 13 in a filing's list of documents."""
    for row in re.findall(r"<tr.*?</tr>", index, re.S | re.I):
        link = re.search(r'href="(?:/ix\?doc=)?([^"]+\.html?)"', row)
        if link and re.search(r"<td[^>]*>\s*EX-13(?:\.\d+)?\s*</td>", row, re.I):
            return link[1]
    return None


# --- the Supreme Court ---

CASE = re.compile(
    r"([A-Z][\w.'’-]*,? v\.? (?:[A-Z][\w.'’-]*))|\bSupreme Court\b.*\b\d{2}-\d{1,4}\b|\b(?:No\.|docket)\s*\d{2}-\d{1,4}\b"
)
COURT = re.compile(
    r"\bthe court['’]s (?:opinion|decision|ruling|judgment)\b|\b(?:majority|dissenting|concurring) opinion\b"
    r"|\bdissent(?:s|ed)?\b|\bopinion of the court\b|\bwrote the (?:majority|dissent|opinion)\b|\bsupreme court\b"
    r"|\bthe court\b.*\b(?:affirm|reverse|vacate|remand)\b|\bdocket(?:ed)?\b|\bpetition\b|\bcertiorari\b|\bjustice [A-Z]", re.I
)
STEPS = re.compile(  # what the court's list of steps in a case tells, and the opinion doesn't
    r"\bdocket(?:ed)?\b(?! (?:no\b|number))|\bpetition\b|\bjudgment issued\b|\bissued? (?:the|its) judgment\b|\bappeals court\b|\blower court\b"
    r"|\btook (?:no )?part\b|\bdissented\b|\bargued\b|\b(?:affirm|reverse|vacate|remand)\b|\bdecided? the (?:case|merits)\b"
    r"|\bwrote the (?:court['’]s |majority |main |lead )?(?:opinion|dissent|majority)\b", re.I)
REASONS = re.compile(r"\b(?:why|h[eo]ld|holding|reason\w*|rules?|ruled|say|said|says|argue|standard|test|mean\w*|explain\w*)\b", re.I)
WARM_TERMS = 4  # terms whose lists are read when the server starts
COURT_WORDS = frozenset(
    "supreme court justice chief united states us u.s january february march april may june july august september october "
    "november december".split()
)


def _terms(years: list[int]) -> list[int]:
    """The terms in which a case of these years was heard, or the last eight. A term starts in October."""
    now = date.today()
    last = now.year if now.month >= 10 else now.year - 1
    terms = [term for year in years for term in (year - 1, year)] or range(last, last - 8, -1)
    return [term for term in dict.fromkeys(terms) if term <= last]


_pdf = threading.Lock()  # the PDF library reads one file at a time


def _pdf_text(raw: bytes) -> str:
    with _pdf:
        document = pypdfium2.PdfDocument(raw)
        try:
            return "\n".join(page.get_textpage().get_text_range() for page in document)
        finally:
            document.close()


def _granted(text: str) -> list[tuple[str, str, str]]:
    """(docket number, name, "") of the cases the court took in a term, with those decided together with another."""
    text = " ".join(text.split())
    found = re.findall(r"\b(\d{2}-\d{1,4}) (?:[#*] ?)?(?:[A-Z]{3} )?([A-Z][^a-z:]+ V\. [^a-z:]+?) (?=Court:)", text)
    found += [(number, name) for name, number in re.findall(
        r"\bfor ((?:(?!\bfor\b)[^:;]){3,120}? v\. [^:;]{3,120}?), No\. (\d{2}-\d{1,4})", text)]
    named = [(number, re.sub(r"\bDept\.", "Department", name, flags=re.I).title()) for number, name in found]
    return [(number, name.replace(" V. ", " v. "), "") for number, name in named]


def _slips(page: str) -> list[tuple[str, str, str]]:
    """(docket number, name, link) of the opinions of one term."""
    rows = re.findall(
        r">\s*(\d{2}-\d{1,4}|\d{2}A\d+|\d+, Orig\.)\s*</td>\s*<td[^>]*>\s*<a href='([^']+)'.*?>([^<]+)</a>", page, re.S
    )
    return [(number, html.unescape(name).strip(), link) for number, link, name in rows]


# --- seats in the House ---

HOUSE = re.compile(
    r"(?=.*(?:\bcensus\b|\bapportion))(?=.*(?:\bseats?\b|\brepresentatives\b|\bapportion)).*\b(?:house|congress\w*|apportion\w*)\b", re.I
)


def _first_table(page: str) -> str | None:
    """The address of the table with each state's count and seats, on the page of one census."""
    found = re.search(r'href="([^"]*table-?0?1\.pdf|[^"]*transmittal-table\.pdf)"', page)
    return found[1] if found else None


# --- Nobel prizes ---

NOBEL = re.compile(r"\bnobel\b|\b(?:19|20)\d\d (?:physics|chemistry|medicine|physiology|literature|peace|economics) laureates?\b", re.I)
LIFE_DATES = re.compile(r"\bborn\b|\bbirth|\bdied?\b", re.I)
FIELDS = {  # words of a question -> the field in the prize's own addresses
    "physics": "physics", "physic": "physics", "chemistry": "chemistry", "medicine": "medicine", "physiology": "medicine",
    "literature": "literature", "peace": "peace", "economic": "economic-sciences", "economics": "economic-sciences",
}
AGE_RECORD = re.compile(r"^(?!.*\b(?:living|alive)\b).*\b(youngest|oldest)\b", re.I)
VAGUE = frozenset(
    "individually alone nobel prize laureate co winner recipient birth born award date day year first later previous before joint "
    "biography history name effect discovery work person the a an and of in for to by at on with who when which".split()
)
WOMAN = frozenset("woman women female mother daughter she her".split())
SHARES = frozenset("who which what part share shared portion half third quarter received won win split between how".split())
MAN = frozenset("man men male father son husband he his".split())


def _prizes(laureates: list[dict]) -> list[dict]:
    """One entry per laureate, with all prizes and the words to find them by."""
    found = []
    for person in laureates:
        origin = (person.get("birth") or person.get("founded") or {}).get("place") or {}
        places = " ".join((origin.get(key) or {}).get("en", "") for key in ("city", "country", "cityNow", "countryNow"))
        name = (person.get("knownName") or person.get("orgName") or {}).get("en", "")
        prizes = [
            (p["awardYear"], FIELDS.get(p["category"]["en"].split()[0].lower(), ""), (p.get("motivation") or {}).get("en", ""))
            for p in person.get("nobelPrizes", [])
        ]
        if not (name and prizes and person.get("fileName")):
            continue
        found.append({
            "born": (person.get("birth") or {}).get("date", ""),
            "name": name, "file": person["fileName"], "gender": person.get("gender"), "prizes": prizes,
            "article": (person.get("wikipedia") or {}).get("english"),
            "words": set(_words(f"{name} {places} {' '.join(p[2] for p in prizes)}")), "own": set(_words(name)),
        })
    return found


def _by_age(query: str, people: list[dict], youngest: bool) -> list[Hit]:
    """The youngest or oldest laureate on the day of the award, 10 December, of all or in one field."""
    words = set(_words(query))
    field = next((FIELDS[w] for w in words if w in FIELDS), None)
    # "she" may only be how the question speaks of the answer.
    gender = "female" if words & (WOMAN - {"she", "her"}) else "male" if words & (MAN - {"he", "his"}) else None
    ages = [
        ((int(year) - int(p["born"][:4])) * 372 + (12 - int(p["born"][5:7])) * 31 + 10 - int(p["born"][8:10]), p, year)
        for p in people if re.fullmatch(r"\d{4}-\d\d-\d\d", p["born"]) and (not gender or p["gender"] == gender)
        for year, f, _ in p["prizes"] if not field or f == field
    ]
    if not ages:
        return []
    _, person, year = (min if youngest else max)(ages, key=lambda found: found[0])
    return _winners(f"nobel {field or ''} {person['name']} {year}", [person])


def _winners(query: str, people: list[dict]) -> list[Hit]:
    """The laureates a description fits best, each with the prize's own page and an article."""
    words = _words(query)
    asked = set(words) - VAGUE
    field = next((FIELDS[w] for w in words if w in FIELDS), None)
    asked -= set(FIELDS)
    gender = "female" if asked & WOMAN and not asked & {"male"} else "male" if asked & MAN else None
    asked -= WOMAN | MAN | SHARES
    years = {w for w in asked if re.fullmatch(r"(?:19|20)\d\d", w)}
    fits = [
        p for p in people
        if (not gender or p["gender"] == gender)
        and any((not field or f == field) and (not years or year in years) for year, f, _ in p["prizes"])
    ]
    if re.search(r"\bborn\b|\bbirth", query, re.I):
        fits = [p for p in fits if p["gender"]]  # a person, not an organisation
    if re.search(r"\bfirst nobel\b", query, re.I) and not any(len(p["own"] & asked) > 1 for p in fits):
        start = min((year for p in fits for year, f, _ in p["prizes"] if not field or f == field), default="")
        fits = [p for p in fits if any(year == start for year, *_ in p["prizes"])]
    counts = Counter(word for p in people for word in p["words"] & asked)

    def worth(person: dict) -> float:
        return sum(math.log(1 + len(people) / counts[w]) for w in person["words"] & (asked - years))

    ranked = sorted(fits, key=worth, reverse=True)
    if field and len(years) == 1 and fits and not worth(ranked[0]):
        # Who won or shared it: the page of the whole prize gives each part.
        name = ranked[0]["prizes"][0][1].replace("-", " ").title()
        return [Hit(f"https://www.nobelprize.org/prizes/{field}/{min(years)}/summary/", f"The Nobel Prize {min(years)}: {name}")]
    if not ranked or not (years and len(fits) <= 3 or worth(ranked[0]) >= 0.6 * math.log(1 + len(people))):
        return []
    best = [p for p in ranked[:4] if worth(p) == worth(ranked[0])]
    if len(best) > 3:
        return []
    hits = []
    for person in best:
        prize = max(
            (p for p in person["prizes"] if (not field or p[1] == field) and (not years or p[0] in years)),
            key=lambda p: (len(set(_words(p[2])) & asked), -int(p[0])),
        )
        title = f"{person['name']} – The Nobel Prize {prize[0]} – Facts"
        hits.append(Hit(f"https://www.nobelprize.org/prizes/{prize[1]}/{prize[0]}/{person['file']}/facts/", title))
    if len(best) == 1 and best[0]["article"]:
        hits.append(Hit(best[0]["article"], best[0]["name"]))
    return hits


# --- internet standards ---

PROTOCOL = re.compile(
    r"^(?!.*\bRFC ?\d)(?=.*\b(?:protocol|headers?|status|frames?|handshake|record types?|methods?|standard|specification"
    r"|response codes?|grant|cookies?|valid|invalid|allowed|legal|permitted)\b).*\b(?:HTTP(?:/[\d.]+)?|TLS|DNS|DNSSEC|SMTP|IMAP|WebSocket|OAuth|QUIC|SSH|FTP|BGP|DHCP"
    r"|IPv[46]|TCP|UDP|JSON|JWT|URI|SIP|LDAP|NTP|MQTT|ICMP|TOTP|HMAC)\b", re.I
)


RULE = re.compile(  # asks what the standard itself says, not how to use some program
    r"\b(?:valid|invalid|allowed|legal|permitted|must|names?|means?|indicates?|tells?|lists?|carr(?:y|ies)|defines?)\b", re.I
)
PROGRAM = re.compile(r"(?<![.?!] )(?<!^)\b[A-Z][a-z]+\b")  # another name in the question: "in Fern"
RFC = re.compile(r"\bRFC ?(\d+)|\brfc(\d+)bis\b")  # or the one a finished draft will replace
FULL_NAMES = {  # protocols whose standard doesn't give the short name in its title
    "smtp": "simple mail transfer", "imap": "internet message access", "bgp": "border gateway 4",
    "dhcp": "dynamic host configuration", "ntp": "network time",
}


def _table(reply: httpx.Response) -> list[list[str]]:
    return list(csv.reader(io.StringIO(reply.text)))[1:]


def _defined_in(query: str, codes: list[list[str]], fields: list[list[str]]) -> str | None:
    """The RFC registered for a status code, by number or name, or for a header field in the query."""
    spaced = f" {' '.join(re.findall(r'[\w-]+', query.lower()))} "
    for number, name, reference, *_ in codes:
        exact = re.search(rf"\b{number}\b", query) if number.isdigit() else None
        if (exact or len(name) > 8 and f" {name.lower()} " in spaced) and (found := RFC.search(reference)):
            return found[1] or found[2]
    named = [row for row in fields if f" {row[0].lower()} " in spaced and (len(row[0]) > 3 or row[0] in query)]
    for row in sorted(named, key=lambda row: -len(row[0])):
        if found := RFC.search(" ".join(row)):
            return found[1] or found[2]
    return None


def _rfcs(reply: httpx.Response) -> list[tuple[str, frozenset[str]]]:
    """(number, words of the title) of the standards in force, newest first, then the main one of each short name."""
    found = []
    main: dict[str, tuple[bool, int, int]] = {}
    for entry in re.split(r"\n\s*\n", reply.text):
        entry = " ".join(entry.split())
        match = re.match(r"(\d{4}) (.+?)\. (?:[A-Z]\.|\w+ \w+\. )", entry)
        if not match or "Obsoleted by" in entry or not re.search(r"Status: (?:PROPOSED|DRAFT|INTERNET) STANDARD", entry):
            continue
        # "Transport Layer Security (TLS)" is asked for as "TLS".
        title = match[2]
        if "Status: INTERNET STANDARD" in entry:
            # The one that explains the short name, "(JSON)", else the one with the shortest title.
            for short in re.findall(r"\b[A-Z]{3,}\b", title):
                fit = (f"({short})" not in title or title.count("(") > 1, len(_words(title)), int(match[1]))
                main[short] = min(fit, main.get(short, fit))
        found.append((match[1].lstrip("0"), frozenset(_words(re.sub(r"\([^)]*\)", "", title))) - TITLE_FILLER))
        for short in re.findall(r"\(([A-Z][\w-]*)\)", title):
            letters = len(re.findall(r"[A-Z]", short))
            title = re.sub(rf"(?:[\w-]+ ){{1,{letters}}}\({short}\)", short, title)
        if title != match[2]:
            found.append((match[1].lstrip("0"), frozenset(_words(title)) - TITLE_FILLER))
    return found[::-1] + [(str(fit[-1]), FULL_STANDARD | {short}) for short, fit in main.items()]


def _main_standard(query: str, standards: list[tuple[str, frozenset[str]]]) -> str | None:
    """The full Internet Standard on the first format or protocol a question names."""
    main = {short: number for number, words in standards if FULL_STANDARD <= words for short in words - FULL_STANDARD}
    return next((main[short] for short in re.findall(r"\b[A-Z]{3,}\b", query) if short in main), None)


FULL_STANDARD = frozenset({"(full standard)"})  # marks an entry with the short names in its title
TITLE_FILLER = frozenset("the a an and of in for to by with from version using protocol".split())


def _standard(query: str, standards: list[tuple[str, frozenset[str]]]) -> str | None:
    """The newest standard whose title stands whole in the query, the longest title first."""
    asked = set(_words(query))
    asked |= {word for short in asked & FULL_NAMES.keys() for word in FULL_NAMES[short].split()}
    marked = set(_words(" ".join(re.findall(r"(?<![\w-])[A-Z]\w*[A-Z]\w*(?![\w-])", query))))  # TLS, WebSocket
    fits = [
        (len(words & asked), -len(words - asked), int(number)) for number, words in standards
        if words and (words <= asked and (len(words) > 1 or words <= marked) or len(words & asked) > max(2, 0.74 * len(words)))
    ]
    return str(max(fits)[2]) if fits else None


# --- lists of titles ---

IANA = re.compile(r"\bIANA\b.*\bregistr|\bregistr.*\bIANA\b", re.I)
PROPOSAL = re.compile(r"\bpython\b.*\b(?:enhancement|proposals?|accepted)\b|\baccepted python\b", re.I)
FILLER = frozenset("the a an and of in for to by with from iana registry registries parameter number protocol python".split())


def _links(page: str, path: str) -> list[tuple[str, str]]:
    """(text, address) of the links to one part of a site."""
    found = re.findall(rf'<a[^>]+href="/?({path.lstrip("/")}[^"#]+)[^"]*"[^>]*>(.*?)</a>', page, re.S)
    return [(html.unescape(re.sub(r"<[^>]+>", " ", text)).strip(), link) for link, text in found]


def _best_title(query: str, titles: list[tuple[str, str]], base: str) -> list[Hit]:
    """The entry whose title stands almost whole in the query."""
    asked = set(_words(query))
    best, worth = None, 0.0
    for title, link in titles:
        words = set(_words(title)) - FILLER
        shared = words & asked
        score = len(shared) ** 2 / len(words) if words else 0
        if len(shared) >= 2 and len(shared) > 0.6 * len(words) and score > worth:
            best, worth = Hit(urljoin(base, link), title), score
    return [best] if best else []
