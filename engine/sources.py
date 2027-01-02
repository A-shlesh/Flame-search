"""Candidate pages: known addresses, official registers, then the web search.

    hits = known_pages("RFC 9111 heuristic freshness")   # the standard's own page
    provider = WithSources(web_provider)                 # these first, a paid search only if needed

Only the query's words are sent out. The engine still opens and checks every page it returns.
"""

from __future__ import annotations

import asyncio
import hashlib
import html
import re
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache
from urllib.parse import quote, urljoin, urlsplit

import httpx

from .fetch import GuardedClient
from .models import EngineError, Hit
from .owners import Owners
from .registers import BROWSER, Registers

AGENT = {"User-Agent": "AgentSearch/0.1 (search engine)"}
WIKI_AGENT = "AgentSearch/0.1 (https://github.com/A-shlesh/Flame-search)"  # it refuses apps that don't say who they are


async def _say_who(request: httpx.Request) -> None:
    """Only the encyclopedia and its data are told which project is asking."""
    if request.url.host.endswith((".wikipedia.org", ".wikidata.org")):
        request.headers["User-Agent"] = WIKI_AGENT


HEDGE_S = 1.5  # how long a register has before the paid search starts as well
EXTRA_S = 3.6  # how long a request to a register or the encyclopedia may take
OWNER_S = 1.2  # how long a check of who owns a site may take


# --- known addresses ---

REPORTERS = {  # as written in a citation, without spaces -> its folder in the open case archive
    "U.S.": "us", "F.": "f", "F.2d": "f2d", "F.3d": "f3d",
    "F.Supp.": "f-supp", "F.Supp.2d": "f-supp-2d", "F.Supp.3d": "f-supp-3d",
}
CITATION = re.compile(r"\b(\d{1,3}) (U\. ?S\.|F\. ?Supp\.(?: ?[23]d)?|F\. ?[23]d|F\.) ?(\d{1,4})\b")
CASE_NAME = re.compile(r"((?:[A-Z][\w.'’&-]*,? (?:(?:of|the|and|for|ex rel\.|rel\.) )*)+v\. (?:[A-Z][\w.'’&-]*,?(?: (?:of|the|and|for))* ?)+)")
CODE = re.compile(r"\b(\d{1,2}) (U\. ?S\. ?C\.|C\. ?F\. ?R\.|CFR|USC)(?: ?§+| section)? ?(\d+[a-z]?(?:\.\d+)?)", re.I)


def article_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="()',:_-")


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
    named = CASE_NAME.search(query)
    for volume, reporter, page in CITATION.findall(query):
        folder = REPORTERS[reporter.replace(" ", "")]
        title = ", ".join(filter(None, (named and named[1].strip(" ,"), f"{volume} {reporter} {page}")))
        if folder == "us":
            found.append(Hit(f"https://www.law.cornell.edu/supremecourt/text/{volume}/{page}", title))
        archive = f"https://static.case.law/{folder}/{volume}/html/{int(page):04}"
        found.extend(Hit(f"{archive}-0{n}.html", title) for n in ((1,) if folder == "us" else (1, 2)))
    return tuple(found)


STOP = frozenset(
    "a an and are as at be by do does for from has have how i in is it its of on or that the this to was were "
    "what when where which who whom will with give find i'm i’m what's what’s who's who’s does did if according".split()
)
NAME = re.compile(
    r"(?:\b(?:1[5-9]|20)\d\d )?\b(?:[A-Z]\.|[A-ZÀ-Þ][\w'’-]*)"
    r"(?:(?: (?:of|the|and|de|la|du))* (?:[A-Z]\.|[A-ZÀ-Þ][\w'’-]*|[dl]['’][A-ZÀ-Þ]\w+))*"
)


def names(query: str) -> list[str]:
    """Capitalised names, such as "Fern Hill Tower" and "2010 Harbour Games", longest first."""
    found = dict.fromkeys(n for n in NAME.findall(query) if n.lower() not in STOP)
    return sorted(found, key=len, reverse=True)


HOSTING = frozenset(
    "github gitlab readthedocs blogspot wordpress medium substack vercel netlify pages web herokuapp".split()
)


# --- everything together ---


def _originals(hits: list[Hit]) -> list[Hit]:
    """The live address of each page found only as a copy in a web archive."""
    copies = ((re.search(r"/web/\d{8,14}[a-z_]*/(https?://.+)", hit.url), hit) for hit in hits)
    return [replace(hit, url=copy[1]) for copy, hit in copies if copy]


LANGUAGES = frozenset(
    "ar bg bn ca cs da de el es et fa fi fr he hi hr hu id it ja ko lt lv ms nb nl no pl pt ro ru "
    "sk sl sr sv th tr uk vi zh cn jp kr tw br".split()
)
LOCALE = re.compile(r"[a-z]{2}[-_][a-z]{2,4}")


def in_english(url: str) -> list[str]:
    """Where a page in another language, for another country or as Markdown has its English web page."""
    parts = urlsplit(url)
    if parts.path.endswith(".md"):
        return [parts._replace(path=re.sub(r"(?:/index)?\.md$", "/", parts.path), query="").geturl()]
    folders = parts.path.split("/")
    for place, folder in enumerate(folders[:4]):
        low = folder.lower()
        if low in LANGUAGES or LOCALE.fullmatch(low) and low not in ("en-us", "en_us"):
            english = "en-us" if LOCALE.fullmatch(low) and "-" in low else "en"
            tries = (english, None) if low in LANGUAGES or "-" in low else (None, english)
            return [
                parts._replace(path="/".join([*folders[:place], *([new] if new else []), *folders[place + 1:]])).geturl()
                for new in tries
            ]
    return []


DATA = re.compile(r"/api/|/w/(?:api|index)\.php|/llms(?:-full)?\.txt|\.jsonl?(?:$|\?)|/wiki/(?:Special|Talk|File):", re.I)
_certain: OrderedDict[str, tuple[Hit, ...]] = OrderedDict()


_passages: OrderedDict[tuple[str, str], str] = OrderedDict()  # (page, question): what the web search found there


EXTRAS = re.compile(r"^(?:hl|utm_\w+|ref|reqsrc|featured_on|fbclid|gclid|wt\.mc_id|source|sc_channel|trk)=", re.I)  # language and advertising


def _without_extras(url: str) -> str:
    """The address without parts that don't change the page."""
    address, mark, rest = url.partition("?")
    query, hash_, part = rest.partition("#")
    kept = "&".join(item for item in query.split("&") if item and not EXTRAS.match(item))
    return url if not mark or kept == query else address + ("?" + kept if kept else "") + hash_ + part


def _page(url: str) -> str:
    parts = urlsplit(url)
    return f"{(parts.hostname or '').removeprefix('www.')}{parts.path.rstrip('/')}?{parts.query}"


_copies: OrderedDict[tuple[str, str], str] = OrderedDict()  # (page, ID): a passage shown from the web search


def _remember(query: str, hits: Sequence[Hit]) -> None:
    for hit in hits:
        _passages.setdefault((_page(hit.url), query), hit.snippet)
    while len(_passages) > 5000:
        _passages.popitem(last=False)


def passage(url: str, query: str) -> str:
    """The passage for which the web search gave this page to this question, or ""."""
    return _passages.get((_page(url), query), "")


def keep_copy(url: str, text: str) -> str:
    """Remember a passage shown for a page, so that /open finds it again. Returns its ID."""
    slice_id = "w-" + hashlib.sha256(text.encode()).hexdigest()[:10]
    _copies[_page(url), slice_id] = text
    while len(_copies) > 5000:
        _copies.popitem(last=False)
    return slice_id


def copied(url: str, slice_id: str) -> str:
    return _copies.get((_page(url), slice_id), "")


def certain_pages(query: str) -> tuple[Hit, ...]:
    """Pages the query surely means, by address or found in a register by an earlier search."""
    return _certain.get(query) or known_pages(query)


def _keep(query: str, hits: list[Hit]) -> list[Hit]:
    _certain[query] = tuple(hits)
    if len(_certain) > 500:
        _certain.popitem(last=False)
    return hits


class WithSources:
    """A web search provider that asks free registers first and pays for a search only if they don't know."""

    ARTICLES = "https://en.wikipedia.org/w/api.php"

    def __init__(self, web, transport: httpx.AsyncBaseTransport | None = None):
        self.web = web
        self._client = httpx.AsyncClient(
            transport=transport, timeout=EXTRA_S, headers=AGENT, trust_env=False, follow_redirects=False,
            event_hooks={"request": [_say_who]})
        self._guarded = None if transport else GuardedClient(frozenset(), HEDGE_S)
        self._registers = Registers(self._client)
        self._owners = Owners(self._client)

    def warm(self) -> None:
        """Call once when the server starts, inside its event loop."""
        self._registers.warm()

    async def aclose(self) -> None:
        await self._registers.aclose()
        await self._owners.aclose()
        if self._guarded:
            await self._guarded.aclose()
        await self._client.aclose()
        await self.web.aclose()

    async def search(self, query: str, limit: int, max_age_days: int | None) -> list[Hit]:
        """An exact address or a register's page, else the web search in its own order."""
        if known := await self._existing(known_pages(query)):
            return _keep(query, known)
        self._owners.prepare(query)
        register = asyncio.create_task(self._registers.find(query))
        web = None
        try:
            await asyncio.wait([register], timeout=HEDGE_S)
            if not (register.done() and register.result()):
                web = asyncio.create_task(self._web(query, limit, max_age_days))
                await web
            if register.done() and register.result():
                return _keep(query, register.result())
            found, failure = web.result()
        finally:
            for task in filter(None, (register, web)):
                task.cancel()
        if failure and not found:
            found = await self._articles(query)  # better than nothing, and free
        return _unique(await self._owners.mark(query, found), failure)

    async def _articles(self, query: str) -> list[Hit]:
        """What the encyclopedia's own search finds. Never raises."""
        asked = {"action": "query", "format": "json", "list": "search", "srlimit": 5, "srsearch": query}
        try:
            found = (await self._client.get(self.ARTICLES, params=asked)).json()["query"]["search"]
            return [Hit(article_url(item["title"]), item["title"], html.unescape(re.sub(r"<[^>]+>", "", item["snippet"])))
                    for item in found]
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return []

    async def _existing(self, pages: Sequence[Hit], strict: bool = False, found: bool = False) -> list[Hit]:
        """Those of the known pages that are there, or don't say in time. /find still opens them.

        `found` marks addresses on sites from a web search: those are asked with the address checks.
        """
        async def there(hit: Hit) -> bool:
            try:
                if found and self._guarded:
                    async with asyncio.timeout(HEDGE_S), self._guarded.stream("HEAD", hit.url, headers={}) as reply:
                        pass
                else:
                    reply = await self._client.head(hit.url, headers=BROWSER, timeout=HEDGE_S)
            except (httpx.TimeoutException, TimeoutError):
                return not strict
            except (httpx.HTTPError, EngineError, OSError, ValueError):
                return False
            moved = urlsplit(urljoin(hit.url, reply.headers.get("Location", "")))
            asked = urlsplit(hit.url)
            same = (moved.hostname, moved.path.rstrip("/")) == (asked.hostname, asked.path.rstrip("/"))
            return reply.status_code == 200 or reply.status_code in (301, 302, 307, 308) and same

        return [hit for hit, ok in zip(pages, await asyncio.gather(*map(there, pages))) if ok]

    async def _web(self, query: str, limit: int, age: int | None) -> tuple[list[Hit], EngineError | None]:
        """What the paid search finds, or why it failed."""
        try:
            found = await self.web.search(query, limit, age)
        except EngineError as exc:
            return [], exc
        found = [replace(hit, url=_without_extras(hit.url)) for hit in found]
        _remember(query, found)
        found = [hit for hit in [*found, *_originals(found)] if not DATA.search(hit.url)]
        return await self._english(query, found), None

    async def _english(self, query: str, hits: list[Hit]) -> list[Hit]:
        """For an English question: a translated page replaced by the English one if there is one."""
        if not query.isascii():
            return hits
        moved = {hit.url: in_english(hit.url) for hit in hits}
        have = {hit.url.rstrip("/") for hit in hits}
        missing = [others for others in moved.values() if not any(url.rstrip("/") in have for url in others)]
        guesses = list({url: Hit(url, "") for others in missing for url in others}.values())[:6]
        real = have | {hit.url.rstrip("/") for hit in await self._existing(guesses, strict=True, found=True)}
        better = {
            url: next((other for other in others if other.rstrip("/") in real), url) for url, others in moved.items()
        }
        return [replace(hit, url=better[hit.url]) for hit in hits]


def _unique(hits: list[Hit], failure: EngineError | None) -> list[Hit]:
    if failure and not hits:
        raise failure
    unique: dict[str, Hit] = {}
    for hit in hits:
        if hit.url not in unique or not unique[hit.url].snippet:
            unique[hit.url] = hit
    return list(unique.values())
