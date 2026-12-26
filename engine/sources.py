"""Candidate pages that need no web search: known addresses, an encyclopedia, release dates.

    hits = known_pages("RFC 9111 heuristic freshness")      # the standard's own page
    provider = WithSources(web_provider)                    # web search plus all of the above
    release = asked_release("newest Fern as of May 1, 2025")  # after the search looked it up

Only the query's words are sent out. The engine still opens and checks every page it returns.
"""

from __future__ import annotations

import asyncio
import html
import re
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from datetime import date
from functools import lru_cache
from urllib.parse import quote, urlsplit

import httpx

from .extract import parse_date
from .models import EngineError, Hit

AGENT = {"User-Agent": "AgentSearch/0.1 (search engine)"}
EXTRA_S = 2.5  # how long the web search's results may wait for the rest
FEW = 5  # web results kept next to a page known by its address
TOTAL_S = 3.7  # for everything; the caller gives up on a search after 4 seconds


# --- time words ---

NEWEST = re.compile(r"\b(?:latest|newest|most recent)\b", re.I)
PREVIOUS = re.compile(
    r"\b(?:previous|prior|preceding|second[- ]newest)\b|\bbefore (?:the )?(?:latest|newest|most recent)\b", re.I
)


# --- known addresses ---

REPORTERS = {  # as written in a citation, without spaces -> its folder in the open case archive
    "U.S.": "us", "F.": "f", "F.2d": "f2d", "F.3d": "f3d",
    "F.Supp.": "f-supp", "F.Supp.2d": "f-supp-2d", "F.Supp.3d": "f-supp-3d",
}
CITATION = re.compile(r"\b(\d{1,3}) (U\. ?S\.|F\. ?Supp\.(?: ?[23]d)?|F\. ?[23]d|F\.) ?(\d{1,4})\b")
CASE_NAME = re.compile(r"((?:[A-Z][\w.'’&-]*,? (?:(?:of|the|and|for|ex rel\.|rel\.) )*)+v\. (?:[A-Z][\w.'’&-]*,?(?: (?:of|the|and|for))* ?)+)")
CODE = re.compile(r"\b(\d{1,2}) (U\. ?S\. ?C\.|C\. ?F\. ?R\.|CFR|USC)(?: ?§+| section)? ?(\d+[a-z]?(?:\.\d+)?)", re.I)


@lru_cache(500)
def known_pages(query: str) -> tuple[Hit, ...]:
    """Pages whose public address follows from a number in the query. They may not exist."""
    found = []
    for number in re.findall(r"\bRFC[ -]?(\d{1,5})\b", query, re.I):
        found.append(Hit(f"https://www.rfc-editor.org/rfc/rfc{int(number)}.html", f"RFC {int(number)}"))
    for number in re.findall(r"\bPEP[ -]?(\d{1,4})\b", query, re.I):
        found.append(Hit(f"https://peps.python.org/pep-{int(number):04}/", f"PEP {int(number)}"))
    for number in re.findall(r"\barXiv:? ?(\d{4}\.\d{4,5})\b", query, re.I):
        found.append(Hit(f"https://arxiv.org/abs/{number}", f"arXiv {number}"))
    for title, code, section in CODE.findall(query):
        kind = "uscode" if "s" in code.lower() else "cfr"
        label = f"{title} {'U.S.C.' if kind == 'uscode' else 'CFR'} {section}"
        found.append(Hit(f"https://www.law.cornell.edu/{kind}/text/{title}/{section}", label))
    if re.search(r"\bproceedings\b|\bfront matter\b", query, re.I):
        this_year = date.today().year
        years = (this_year - 1,) if PREVIOUS.search(query) else (this_year, this_year - 1)
        for venue in re.findall(r"\b(?:ACL|EMNLP)\b", query)[:1]:
            # Each volume starts with its front matter, numbered 0.
            volume = {"ACL": "acl-long", "EMNLP": "emnlp-main"}[venue]
            found.extend(
                Hit(f"https://aclanthology.org/{year}.{volume}.0.pdf", f"{venue} {year} proceedings front matter")
                for year in years
            )
    named = CASE_NAME.search(query)
    for volume, reporter, page in CITATION.findall(query):
        folder = REPORTERS[reporter.replace(" ", "")]
        title = ", ".join(filter(None, (named and named[1].strip(" ,"), f"{volume} {reporter} {page}")))
        if folder == "us":
            found.append(Hit(f"https://www.law.cornell.edu/supremecourt/text/{volume}/{page}", title))
        archive = f"https://static.case.law/{folder}/{volume}/html/{int(page):04}"
        found.extend(Hit(f"{archive}-0{n}.html", title) for n in ((1,) if folder == "us" else (1, 2)))
    return tuple(found)


# --- encyclopedia ---

ENCYCLOPEDIC = re.compile(
    r"\bbirth|\bborn\b|\bbiography\b|\bnamesake\b|\bnamed? (?:for|after)\b|\bhistory\b|\bfounde[rd]\b"
    r"|\bopen(?:ed|ing) (?:year|date|as)|\bdedicat|\bcensus\b|\bpopulation\b|\bmedals?\b|\bolympics?\b"
    r"|\bworld cup\b|\bstandings\b|\bchampionships?\b|\bnobel\b|\blaureate|\bexplorer\b|\bdiscover(?:ed|y)\b"
    r"|\binvent(?:ed|or)|\barchitect\b|\bdesigner\b|\b(?:longest|tallest|largest|highest|deepest|oldest)\b"
    r"|\blaunch (?:year|date)|\bhow (?:tall|high|long|deep|old|far)\b|^(?:who|when|where)\b"
    r"|\bin what year\b|\bcapital of\b|\b(?:height|length|depth|area|speed|mass|temperature) of\b", re.I
)
NOT_ENCYCLOPEDIC = re.compile(
    r"\bv\. |\b10-?K\b|\bannual report\b|\bRFC\b|\bPEP\b|\brelease|\bversion\b|\bAPI\b|\bdocumentation\b"
    r"|\bopening hours\b|\bpric(?:e|ing)\b", re.I
)
STOP = frozenset(
    "a an and are as at be by do does for from has have how i in is it its of on or that the this to was were "
    "what when where which who whom will with give find".split()
)
NAME = re.compile(
    r"(?:\b(?:1[5-9]|20)\d\d )?\b(?:[A-Z]\.|[A-ZÀ-Þ][\w'’-]*)"
    r"(?:(?: (?:of|the|and|de|la|du))* (?:[A-Z]\.|[A-ZÀ-Þ][\w'’-]*|[dl]['’][A-ZÀ-Þ]\w+))*"
)


def is_encyclopedic(query: str) -> bool:
    return bool(ENCYCLOPEDIC.search(query) and not NOT_ENCYCLOPEDIC.search(query))


def names(query: str) -> list[str]:
    """Capitalised names, such as "Musée d'Orsay" and "2018 FIFA World Cup", longest first."""
    found = dict.fromkeys(n for n in NAME.findall(query) if n.lower() not in STOP)
    return sorted(found, key=len, reverse=True)


def article_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="()',:_-")


class Encyclopedia:
    URL = "https://en.wikipedia.org/w/api.php"
    LIMIT = 4

    def __init__(self, client: httpx.AsyncClient):
        self._client = client
        self._rest_until = 0.0
        self._known: OrderedDict[str, list[Hit]] = OrderedDict()

    async def search(self, query: str) -> list[Hit]:
        """The best articles, and those titled with a name in the query. Never raises."""
        if query in self._known:
            return self._known[query]
        titles = [name for name in names(query) if " " in name][:2]
        if time.monotonic() < self._rest_until:
            return self.pages(titles)
        words = [w for w in re.findall(r"[\w'’-]+", query) if w.lower() not in STOP][:30]
        asked = {
            "action": "query", "format": "json", "list": "search", "srlimit": self.LIMIT,
            "srsearch": " OR ".join(words),
        }
        if titles:
            asked |= {"titles": "|".join(titles), "redirects": 1}
        try:
            reply = await self._client.get(self.URL, params=asked)
            if reply.status_code != 200:
                wait = reply.headers.get("Retry-After", "")
                self._rest_until = time.monotonic() + (int(wait) if wait.isdigit() else 30)
                return self.pages(titles)
            found = reply.json()["query"]
            exact = [p["title"] for p in found.get("pages", {}).values() if "pageid" in p]
            notes = {item["title"]: item.get("snippet", "") for item in found["search"]}
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return self.pages(titles)
        hits = self.pages([*exact, *notes], notes)
        self._known[query] = hits
        if len(self._known) > 500:
            self._known.popitem(last=False)
        return hits

    @staticmethod
    def pages(titles: list[str], notes: dict[str, str] | None = None) -> list[Hit]:
        def snippet(title: str) -> str:
            return html.unescape(re.sub(r"<[^>]+>", "", (notes or {}).get(title, "")))

        return [
            Hit(article_url(title), title, snippet(title))
            for title in dict.fromkeys(titles)
        ]


def named_by_results(query: str, hits: list[Hit]) -> list[str]:
    """Up to three names that several results mention and the query doesn't: often the answer's subject."""
    asked = set(re.findall(r"\w+", query.lower()))
    counts: Counter[str] = Counter()
    for hit in hits:
        titled = {name for part in re.split(r"[|:,(–—]| - ", hit.title) for name in names(_spaced(part))}
        for name in titled | set(names(_spaced(hit.snippet))):
            name = re.sub(r"^The ", "", name)
            words = name.split()
            if 2 <= len(words) <= 4 and not set(re.findall(r"\w+", name.lower())) <= asked:
                counts[name] += 2 if {name, f"The {name}"} & titled else 1
    return [name for name, count in counts.most_common(3) if count >= 4]


def _spaced(text: str) -> str:
    """Initials apart, as reference works write them: "I.M. Pei" becomes "I. M. Pei"."""
    return re.sub(r"\b([A-Z]\.)(?=[A-Z])", r"\1 ", text)


# --- releases ---

HOSTING = frozenset(
    "github gitlab readthedocs blogspot wordpress medium substack vercel netlify pages web herokuapp".split()
)

AS_OF = re.compile(r"\bas of ([A-Z][a-z]+ \d{1,2},? \d{4}|\d{4}-\d{2}-\d{2})")


@dataclass(frozen=True)
class Release:
    name: str
    version: str  # of the series, such as "3.4"
    day: str = ""  # YYYY-MM-DD, if known
    site: str = ""  # the project's own domain, if known
    pages: tuple[str, ...] = ()  # addresses its notes should have, going by those of other releases


@dataclass(frozen=True)
class Product:
    name: str
    site: str
    series: tuple[dict, ...]


def as_of(query: str) -> str:
    """The day a "newest as of" question is about, as YYYY-MM-DD, or ""."""
    found = AS_OF.search(query) if NEWEST.search(query) else None
    return (parse_date(re.sub(r"(\w+) (\d{1,2}),? (\d{4})", r"\1 \2, \3", found[1])) or "") if found else ""


_asked: OrderedDict[str, Release] = OrderedDict()


def asked_release(query: str) -> Release | None:
    """The release a question means, if a search for it has already looked that up."""
    return _asked.get(query)


def find_release(query: str, product: Product, hits: list[Hit]) -> Release | None:
    """The newest release on the asked day, or the one before it, from the product's list or result titles."""
    limit, place = as_of(query), 1 if PREVIOUS.search(query) else 0
    major = re.search(r"\b(\d+)\.x\b", query)
    fits = {}
    for item in product.series:
        if item["releaseDate"] <= limit and (item.get("isLts") or not re.search(r"\bLTS\b", query)):
            fits[item["name"]] = item
    if major:
        fits = {name: item for name, item in fits.items() if name.startswith(f"{major[1]}.")}
    if len(fits) <= place:
        fits = dict.fromkeys(_versions_in_titles(hits, limit), {})
    ordered = sorted(fits, key=_numbers, reverse=True)
    if len(ordered) == 1 and place and not ordered[0].endswith(".0"):
        first, last = ordered[0].rsplit(".", 1)
        ordered.append(f"{first}.{int(last) - 1}")
        fits[ordered[1]] = {}
    if len(ordered) <= place:
        return None
    version = ordered[place]
    release = Release(
        product.name, version, fits[version].get("releaseDate", ""), product.site, _note_pages(product, version)
    )
    _asked[query] = release
    if len(_asked) > 500:
        _asked.popitem(last=False)
    return release


def _versions_in_titles(hits: list[Hit], limit: str) -> set[str]:
    """Series in titles such as "Fern Release 3.50.2 On 2025-05-29"."""
    found = set()
    for hit in hits:
        version = re.search(r"\b(\d+\.\d+)\.\d+\b", hit.title)
        day = re.search(r"\d{4}-\d{2}-\d{2}", hit.title)
        if version and day and day[0] <= limit:
            found.add(version[1])
    return found


def _note_pages(product: Product, version: str) -> tuple[str, ...]:
    """Addresses made by putting this version where another release's own page has its number."""
    pages = {}
    for item in product.series:
        link = ((item.get("latest") or {}).get("link") or "").partition("#")[0]
        if not product.site or product.site not in (urlsplit(link).hostname or ""):
            continue
        for number in (item["latest"].get("name") or "", item["name"]):
            if number and number in link.rpartition("//")[2].partition("/")[2]:
                pages[link.replace(number, version).replace(f"/{item['name']}/", f"/{version}/")] = None
                break
    return tuple(pages)[:2]


class Releases:
    """What a public list of software life cycles knows about a product."""

    URL = "https://endoflife.date/api/v1/products/{}/"
    KEEP_S = 6 * 3600

    def __init__(self, client: httpx.AsyncClient):
        self._client = client
        self._known: dict[str, tuple[float, Product]] = {}

    async def product(self, query: str) -> Product | None:
        """The product a "newest release" question names. Never raises."""
        if not re.search(r"\b(?:releases?|released|series|versions?|LTS)\b", query):
            return None
        for name in names(AS_OF.sub(" ", query))[:3]:
            subject = " ".join(w for w in name.split() if w not in ("LTS", "Newest", "Latest", "Previous"))
            if subject and (product := await self._look_up(subject)):
                return product
        return None

    async def _look_up(self, name: str) -> Product | None:
        key = re.sub(r"\W+", "-", name.lower()).strip("-")
        kept = self._known.get(key)
        if kept and time.monotonic() - kept[0] < self.KEEP_S:
            return kept[1]
        try:
            reply = await self._client.get(self.URL.format(key))
            if reply.status_code != 200:
                return None
            found = reply.json()["result"]
            home = urlsplit(found["links"].get("releasePolicy") or "").hostname or ""
            series = tuple(s for s in found["releases"] if s.get("name") and s.get("releaseDate"))
        except (httpx.HTTPError, ValueError, KeyError, AttributeError, TypeError):
            return None
        shared = HOSTING & set(home.split("."))  # such as a project page on GitHub
        product = Product(name, "" if shared else ".".join(home.split(".")[-2:]), series)
        self._known[key] = (time.monotonic(), product)
        return product


def _numbers(version: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", version))


# --- everything together ---


def _originals(hits: list[Hit]) -> list[Hit]:
    """The live address of each page found only as a copy in a web archive."""
    copies = ((re.search(r"/web/\d{8,14}[a-z_]*/(https?://.+)", hit.url), hit) for hit in hits)
    return [replace(hit, url=copy[1]) for copy, hit in copies if copy]


class WithSources:
    """A web search provider that also offers the sources above, at the same time."""

    def __init__(self, web, transport: httpx.AsyncBaseTransport | None = None):
        self.web = web
        self._client = httpx.AsyncClient(
            transport=transport, timeout=EXTRA_S, headers=AGENT, trust_env=False, follow_redirects=False
        )
        self._encyclopedia = Encyclopedia(self._client)
        self._releases = Releases(self._client)

    async def aclose(self) -> None:
        await self._client.aclose()
        await self.web.aclose()

    async def search(self, query: str, limit: int, max_age_days: int | None) -> list[Hit]:
        """All sources together. Fails only if the web search does and nothing else helps."""
        began = time.monotonic()
        extras = [asyncio.create_task(self._articles(query)), asyncio.create_task(self._product(query))]
        failure = None
        try:
            found = await self.web.search(query, limit, max_age_days)
        except EngineError as exc:
            found, failure = [], exc
        finally:
            left = max(0.2, EXTRA_S - (time.monotonic() - began))
            done, late = await asyncio.wait(extras, timeout=left)
            for task in late:
                task.cancel()
        articles, product = (task.result() if task in done else None for task in extras)
        if known_pages(query):
            found = found[:FEW]  # the page itself is what counts, so leave it the time to open
        hits = [*known_pages(query), *(articles or []), *found, *_originals(found)]
        if is_encyclopedic(query):
            hits = Encyclopedia.pages(named_by_results(query, found)) + hits
        if product and (release := find_release(query, product, found)):
            notes = [Hit(url, f"{release.name} {release.version} release notes") for url in release.pages]
            left = TOTAL_S - (time.monotonic() - began)
            hits = [*notes, *await self._announcement(release, limit, left), *hits]
        if failure and not hits:
            raise failure
        unique: dict[str, Hit] = {}
        for hit in hits:
            if hit.url not in unique or not unique[hit.url].snippet:
                unique[hit.url] = hit
        return list(unique.values())

    async def _articles(self, query: str) -> list[Hit]:
        return await self._encyclopedia.search(query) if is_encyclopedic(query) else []

    async def _product(self, query: str) -> Product | None:
        return await self._releases.product(query) if as_of(query) else None

    async def _announcement(self, release: Release, limit: int, seconds: float) -> list[Hit]:
        """Results of a search for that release's own page, on the project's own site if we know it."""
        month = date.fromisoformat(release.day).strftime(" %B %Y") if release.day else ""
        version = release.version if release.day else f"{release.version}.0"
        try:
            async with asyncio.timeout(seconds):
                sites = {"sites": [release.site]} if release.site else {}
                return await self.web.search(
                    f"{release.name} {version} released{month} announcement", limit, None, **sites
                )
        except (EngineError, TimeoutError):
            return []
