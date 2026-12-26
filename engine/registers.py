"""Free public registers that lead straight to an original page, so no paid search is needed.

    hits = await Registers(client).find(query)

Company filings (SEC), Nobel laureates, IANA registries and Python proposals. The lists are read
whole and searched here, so the query itself is not sent to them.
"""

from __future__ import annotations

import asyncio
import html
import importlib.util
import math
import re
import sys
import time
from collections import Counter
from collections.abc import Callable
from urllib.parse import urljoin

import httpx

from .extract import parse_date
from .models import Hit

# httpcore looks for this optional package at every lock. Where it isn't installed, that search of
# the disk took a quarter of the processor time with many pages open. This makes it fail at once.
if importlib.util.find_spec("sniffio") is None:
    sys.modules["sniffio"] = None

BROWSER = {"User-Agent": "Mozilla/5.0 (compatible; AgentSearch/0.1)"}
KEEP_S = 12 * 3600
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
        if not self._ready:  # the long lists, so that later questions don't wait for them
            self._ready = asyncio.create_task(self._get_ready())
        for asks, look_up in (
            (FILING, self._filings), (NOBEL, self._laureates), (IANA, self._registries), (PROPOSAL, self._proposals),
        ):
            if asks.search(query):
                try:
                    return await look_up(query)
                except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError):
                    return []
        return []

    async def aclose(self) -> None:
        for task in filter(None, (self._ready, *self._reading.values())):
            task.cancel()

    async def _get_ready(self) -> None:
        await asyncio.gather(self._companies(), self._people(), return_exceptions=True)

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
        if not (company := _company(query, companies)):
            return []
        cik = f"{company['cik_str']:010}"
        about = await self._read(f"https://data.sec.gov/submissions/CIK{cik}.json", lambda r: r.json()["filings"])
        days = sorted(filter(None, map(stamp, FULL_DATE.findall(query))))
        years = re.findall(r"(?<!\d)(?:FY ?)?((?:19|20)\d{2})\b", query)
        if not (days or years):
            return []
        report = _annual_report(about["recent"], days, years)
        for part in about.get("files", []):
            if not report and part["filingFrom"][:4] <= str(int((days or years)[-1][:4]) + 1) and (
                part["filingTo"] >= (days or years)[-1]
            ):
                older = await self._read(f"https://data.sec.gov/submissions/{part['name']}", lambda r: r.json())
                report = _annual_report(older, days, years)
        if not report:
            return []
        number, filed, period, document = report
        folder = f"https://www.sec.gov/Archives/edgar/data/{company['cik_str']}/{number.replace('-', '')}/"
        exhibit = await self._read(f"{folder}{number}-index.htm", lambda r: _annual_exhibit(r.text))
        name = f"{company['title']} ({company['ticker']}) 10-K, period ended {period}"
        if exhibit:
            # The statements are in the annual report to shareholders, attached to the 10-K.
            return [Hit(urljoin(folder, exhibit), f"{name}, Exhibit 13", date=filed)]
        return [Hit(folder + document, name, date=filed)]

    # --- Nobel prizes ---

    def _people(self):
        return self._read(
            "https://api.nobelprize.org/2.1/laureates?limit=1500&format=json",
            lambda r: _prizes(r.json()["laureates"]),
        )

    async def _laureates(self, query: str) -> list[Hit]:
        return _winners(query, await self._people())

    # --- registries and proposals ---

    async def _registries(self, query: str) -> list[Hit]:
        found = await self._read("https://www.iana.org/protocols", lambda r: _links(r.text, r"/assignments/"))
        return _best_title(query, found, "https://www.iana.org/")

    async def _proposals(self, query: str) -> list[Hit]:
        found = await self._read(
            "https://peps.python.org/api/peps.json",
            lambda r: [(p["title"], f"pep-{int(n):04}/") for n, p in r.json().items()],
        )
        return _best_title(query, found, "https://peps.python.org/")


# --- annual reports ---

FILING = re.compile(r"\bannual report|\b10[- ]?k\b", re.I)
LEGAL = frozenset("the a of company corporation corp inc co plc ltd llc group holding".split())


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
    return min(fits, key=lambda c: len(set(_words(c["title"])) - set(asked) - LEGAL), default=None)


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


def _annual_exhibit(index: str) -> str | None:
    """The address of Exhibit 13 in a filing's list of documents."""
    for row in re.findall(r"<tr.*?</tr>", index, re.S | re.I):
        link = re.search(r'href="(?:/ix\?doc=)?([^"]+\.html?)"', row)
        if link and re.search(r"<td[^>]*>\s*EX-13(?:\.\d+)?\s*</td>", row, re.I):
            return link[1]
    return None


# --- Nobel prizes ---

NOBEL = re.compile(r"\bnobel\b", re.I)
FIELDS = {  # words of a question -> the field in the prize's own addresses
    "physics": "physics", "chemistry": "chemistry", "medicine": "medicine", "physiology": "medicine",
    "literature": "literature", "peace": "peace", "economic": "economic-sciences", "economics": "economic-sciences",
}
VAGUE = frozenset(
    "nobel prize laureate co winner recipient birth born award date day year first later previous before joint "
    "biography history name effect discovery work person the a an and of in for to by at on with who when which".split()
)
WOMAN = frozenset("woman women female mother daughter she her".split())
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
            "name": name, "file": person["fileName"], "gender": person.get("gender"), "prizes": prizes,
            "article": (person.get("wikipedia") or {}).get("english"),
            "words": set(_words(f"{name} {places} {' '.join(p[2] for p in prizes)}")), "own": set(_words(name)),
        })
    return found


def _winners(query: str, people: list[dict]) -> list[Hit]:
    """The laureates a description fits best, each with the prize's own page and an article."""
    words = _words(query)
    asked = set(words) - VAGUE
    field = next((FIELDS[w] for w in words if w in FIELDS), None)
    asked -= set(FIELDS)
    gender = "female" if asked & WOMAN and not asked & {"male"} else "male" if asked & MAN else None
    asked -= WOMAN | MAN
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
