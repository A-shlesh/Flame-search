"""Candidate pages that need no web search: known addresses, registers, an encyclopedia, release dates.

    hits = known_pages("RFC 9111 heuristic freshness")      # the standard's own page
    provider = WithSources(web_provider)                    # these first, a paid search only if needed
    release = asked_release("newest Fern as of May 1, 2025")  # after the search looked it up

Only the query's words are sent out. The engine still opens and checks every page it returns.
"""

from __future__ import annotations

import asyncio
import hashlib
import html
import inspect
import re
import time
from collections import Counter, OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from functools import lru_cache
from urllib.parse import quote, urljoin, urlsplit

import httpx

from .extract import parse_date
from .fetch import GuardedClient
from .models import EngineError, Hit
from .registers import AGE_RECORD, BROWSER, NOBEL, Registers

AGENT = {"User-Agent": "AgentSearch/0.1 (search engine)"}
WIKI_AGENT = "AgentSearch/0.1 (https://github.com/A-shlesh/hack-the-flame)"  # it refuses bursts from unnamed apps


async def _say_who(request: httpx.Request) -> None:
    """Only the encyclopedia and its data are told which project is asking."""
    if request.url.host.endswith((".wikipedia.org", ".wikidata.org")):
        request.headers["User-Agent"] = WIKI_AGENT
HEDGE_S = 1.5  # how long a free source has before the paid search starts as well
EXTRA_S = 3.6  # how long a paid search's results may wait for a free source
MORE_S = 1.6  # and how much longer if a question needs several articles, one after another
SLOW_S = 1.6  # after this, a request to the encyclopedia is sent once more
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
GAMES = re.compile(r"\b(\d{4})\b(?: [A-Z][\w.]*)* (Summer|Winter) (?:Olympics|Olympic Games)\b")
EVENT = re.compile(r"\b(\d{4} (?:[A-Z][\w'’]*\.? )+(?:World Cup|census))\b")
CODE = re.compile(r"\b(\d{1,2}) (U\. ?S\. ?C\.|C\. ?F\. ?R\.|CFR|USC)(?: ?§+| section)? ?(\d+[a-z]?(?:\.\d+)?)", re.I)


ENCYCLOPEDIA_HOST = "en.wikipedia.org"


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
    if re.search(r"\bproceedings\b|\bfront matter\b", query, re.I):
        this_year = date.today().year
        # For "the edition before", the one before that shows where it stands.
        years = (this_year - 1, this_year - 2) if PREVIOUS.search(query) else (this_year, this_year - 1)
        for venue in re.findall(r"\b(?:ACL|EMNLP)\b", query)[:1]:
            # Each volume starts with its front matter, numbered 0.
            volume = {"ACL": "acl-long", "EMNLP": "emnlp-main"}[venue]
            found.extend(
                Hit(f"https://aclanthology.org/{year}.{volume}.0.pdf", f"{venue} {year} proceedings front matter")
                for year in years
            )
    if (games := GAMES.search(query)) and re.search(r"\bmedals?\b", query, re.I):
        title = f"{games[1]} {games[2].title()} Olympics medal table"
        found.append(Hit(article_url(title), title))
    elif event := EVENT.search(query):
        found.append(Hit(article_url(event[1]), event[1]))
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
    r"|\blaunch (?:year|date)|\bhow (?:tall|high|long|deep|old|far)\b|(?:^|[.?!] )(?:who|when|where)\b"
    r"|\bin what year\b|\bcapital of\b|\b(?:height|length|depth|area|speed|mass|temperature) of\b", re.I
)
NOT_ENCYCLOPEDIC = re.compile(
    r"\bv\. |\b10-?K\b|\bannual report\b|\bRFC\b|\bPEP\b|\brelease|\bversion\b|\bAPI\b|\bdocumentation\b"
    r"|\bopening hours\b|\bpric(?:e|ing)\b|\bhow long (?:does|do|can|will)\b"
    r"|\bdocket(?:ed)?\b|\bpetition\b|\bcertiorari\b|\bdissent|\bappeals court\b|\bfiscal\b|\bapportionment\b", re.I
)
STOP = frozenset(
    "a an and are as at be by do does for from has have how i in is it its of on or that the this to was were "
    "what when where which who whom will with give find i'm i’m what's what’s who's who’s does did if according".split()
)
NAME = re.compile(
    r"(?:\b(?:1[5-9]|20)\d\d )?\b(?:[A-Z]\.|[A-ZÀ-Þ][\w'’-]*)"
    r"(?:(?: (?:of|the|and|de|la|du))* (?:[A-Z]\.|[A-ZÀ-Þ][\w'’-]*|[dl]['’][A-ZÀ-Þ]\w+))*"
)


SEASON = re.compile(
    r"\b(\d{4})(?:[-–/](\d{2}|\d{4}))? ((?:[A-Z][\w'’]*\.? ?|(?<=[a-z] )\d |de |of |the ){1,6}?)(?:(?:season|final|regular|drivers|constructors"
    r"|championship)\W* ?)*(?:standings|table|season|champion\w*)\b", re.I
)


NAME_FIRST = re.compile(r"\b((?:[A-Z][\w.]*|\d) ?(?:[A-Z][\w.]* ?|\d ?)*)['’]s (\d{4}(?:[-–/]\d{2,4})?) ")  # "Fern League's 2021 table"


def seasons(query: str) -> list[str]:
    """Titles a league's or series' season may have, for a question about its standings."""
    query = NAME_FIRST.sub(r"\2 \1 ", query)
    if not (found := SEASON.search(query)) or not re.search(r"\bstandings|\btable\b|\bchampion|\bpoints\b|\bwins\b", query, re.I):
        return []
    start, end, name = found[1], found[2], found[3].strip()
    name = re.sub(r"(?: (?:Season|Final|Drivers|Constructors|World|Championship|League Table)\W*)+$", "", name)
    if not name or re.search(r"\bOlympic|\bWorld Cup\b", name):
        return []
    if end:
        year = f"{start}–{end[-2:]}"
        return [f"{year} {name} season", f"{year} {name}"]
    return [f"{start} {name} season", f"{start} {name} World Championship", f"{start} {name}"]


def is_results_page(hit: Hit, query: str) -> bool:
    """True for the season's results on the site of the series itself: "fernleague.org" for the Fern League,
    and "fernseries.org" for "FS", if the page's title or address has the season's year."""
    titles = seasons(query)
    if not titles:
        return False
    year, series = re.match(r"(\d{4})\S* (.+?)(?: season)?$", titles[0]).groups()
    labels = (urlsplit(hit.url).hostname or "").lower().split(".")
    if len(labels) > 2 and labels[-2] in ("co", "com", "org"):
        labels.pop()
    site, short = labels[-2] if len(labels) > 1 else "", re.sub(r"[^a-z0-9]", "", series.lower())
    spelled = re.fullmatch(rf"{short[0]}[a-z]+{short[1:]}", site) if re.fullmatch(r"[a-z]\d", short) else None  # "f1"
    about = f"{hit.title} {urlsplit(hit.url).path}"
    if re.search(r"\bclassification\b", about, re.I):  # of one race
        return False
    return bool((site == short or spelled) and year in about and re.search(r"standings|\btable|ranking", about, re.I))


def results_query(query: str) -> str:
    """A short search for a season's official results: "2015 Fern League table official results"."""
    found = SEASON.search(NAME_FIRST.sub(r"\2 \1 ", query))
    return f"{found[0]} official results" if found else query


SAYS = re.compile(
    r"\b(?:[Dd]oes|[Dd]o|[Dd]id) ([A-Z][\w.]+) (?:say|state|recommend|advise|consider|describe|claim|define)s?\b(?: that)?"
    r"|\b[Aa]ccording to ([A-Z][\w.]+),?|\b[Ii]n ([A-Z][\w.]+)['’]s (?:[\w-]+ ){0,3}(?:guidance|documentation|docs|guides?),?")


def said_by(query: str) -> tuple[str, str]:
    """Whose words a question asks for, and the question without that: "Does Fern say locks are needed?"."""
    found = SAYS.search(query)
    if not found:
        return "", query
    rest = " ".join((query[: found.start()] + query[found.end():]).split())
    return next(filter(None, found.groups())).lower(), rest


MANUAL = re.compile(r"(?:docs|developers?|learn|support)\.")


def is_manual(url: str, query: str) -> bool:
    """True for the documentation of the company whose words the question asks for."""
    company, host = said_by(query)[0], urlsplit(url).hostname or ""
    return bool(company and MANUAL.match(host) and company in host.split("."))


def manual_sites(company: str, hits: Sequence[Hit]) -> list[str]:
    """Where the company may keep its documentation, next to its sites among the results."""
    hosts = dict.fromkeys((urlsplit(hit.url).hostname or "").removeprefix("www.") for hit in hits)
    own = [host for host in hosts if company in host.split(".")[:-1] and not host.endswith((".github.io", ".gitlab.io"))]
    manuals = [host for host in own if MANUAL.match(host)]
    bases = [host for host in own if host not in manuals][:2]
    return manuals[:2] + [f"{start}.{host}" for host in bases or [f"{company}.com"] for start in ("docs", "developers", "developer")]


TWO_VERSIONS = re.compile(r"\b([A-Z][\w.+#]*(?: [A-Z][\w.+#]*)?) v?(\d+(?:\.\d+)+)\b.*?(?<![\d.])v?(\d+(?:\.\d+)+)(?![\d.]*\d)", re.S)
APART = re.compile(r"\b(?:days?|weeks?|months?|years?|dates?|when|later|earlier|sooner|elapsed|interval)\b", re.I)


def two_releases(query: str) -> tuple[str, str, str] | None:
    """The product and both versions, for a question about the time between two releases."""
    found = TWO_VERSIONS.search(query) if APART.search(query) else None
    if not found or found[2] == found[3]:
        return None
    product = " ".join(word for word in found[1].split() if word.lower() not in STOP)  # not "Did Fern"
    return (product, found[2], found[3]) if product else None


def _release_page(hits: Sequence[Hit], product: str, version: str) -> Hit | None:
    """The page on that very version on the product's own site."""
    name = re.sub(r"[^a-z0-9]", "", product.lower())
    number = r"[._-]?".join(version.split("."))
    for hit in hits:
        parts = urlsplit(hit.url)
        site = "".join((parts.hostname or "").split(".")[-2:-1]).replace("-", "")
        own = site == name or len(name) > 3 and site.startswith(name)
        last = parts.path.rstrip("/").rsplit("/", 1)[-1]
        if own and re.search(rf"(?<![\d.]){number}(?![\d]|[._-]?\d|[._-]?(?:rc|alpha|beta|[ab]\d|release-candidate))", last):
            return hit
    return None


def is_encyclopedic(query: str) -> bool:
    return bool(ENCYCLOPEDIC.search(query) and not NOT_ENCYCLOPEDIC.search(query))


def names(query: str) -> list[str]:
    """Capitalised names, such as "Fern Hill Tower" and "2010 Harbour Games", longest first."""
    found = dict.fromkeys(n for n in NAME.findall(query) if n.lower() not in STOP)
    return sorted(found, key=len, reverse=True)


RELATIONS = [  # what a question asks about a thing, and how the article on it says so
    (r"\bnamesake\b|\bnamed? (?:for|after)\b|\bgave (?:his|her) name", r"\bnamed\b|\beponym|\bhonou?r"),
    (r"\barchitect|\bdesign", r"\barchitects?\b|\bdesign"),
    (r"\bengineer", r"\bengineer|\bdesign"),
    (r"\bfounder|\bfounded by\b", r"\bfound(?:ed|er)|\bestablished"),
    (r"\binvent", r"\binvent"), (r"\bdiscover", r"\bdiscover"),
    (r"\bexplorer\b", r"\bexplor|\bnamed\b"),
]
SUPERLATIVE = re.compile(r"\b(?:longest|tallest|largest|highest|deepest|oldest)\b", re.I)
RECORD = re.compile(r"\b(?:youngest|oldest|first|last|only)\b.*\bever\b|\b(?:youngest|oldest)\b", re.I)  # one of all, so none by name
TRADES = re.compile(r"\b(?:architect|engineer|explorer|astronomer|physicist|politician|author|artist|inventor)\b", re.I)
LIFE = re.compile(r"\(?\bborn\b[^.;]{0,60}\d{4}|\([^()]{0,120}\d{4}\s?[–-]\s?[^()]{0,40}\d{4}\)", re.I)
BIRTH = re.compile(r"\bbirth|\bborn\b", re.I)


class Encyclopedia:
    URL = "https://en.wikipedia.org/w/api.php"
    SOURCE = "https://en.wikipedia.org/w/index.php"
    LIMIT = 4
    STEPS = 3  # from a thing, to the person it is named after, to that person's article

    def __init__(self, client: httpx.AsyncClient):
        self._client = client
        self._rest_until = 0.0
        self._known: OrderedDict[str, tuple[list[Hit], int]] = OrderedDict()

    async def search(self, query: str) -> tuple[list[Hit], int]:
        """The best articles, and how many of the first surely answer (0 to 2). Never raises."""
        if query in self._known:
            return self._known[query]
        titles = _titles(query)
        words = [w for w in re.findall(r"[\w'’-]+", query) if w.lower() not in STOP][:30]
        reply = await self._ask(
            {"list": "search", "srlimit": self.LIMIT, "srsearch": " OR ".join(words)}, titles
        )
        if reply is None:
            return self.pages(titles), False
        busy = time.monotonic() < self._rest_until
        intros, notes = reply
        lead = await self._follow(query, dict(intros), notes)
        sure = bool(lead)
        if not lead and not BIRTH.search(query):
            lead = next(iter(intros), "")  # the thing itself, if nothing further is asked
            sure = bool(lead) and _word_set(lead) <= _word_set(query) and not _describes(query)
            if not lead:  # "Fern glass entrance tower architect": found by search, and all its words were asked
                asked = _word_set(query)
                lead = next((name for name in notes if len(_word_set(name)) > 1 and _word_set(name) <= asked), "")
                sure = bool(lead)
        elif lead and (thing := _says_it(query, intros)) and thing != lead:
            # "Namesake of X": the article on X says it, and the person's own article adds to it.
            hits = self.pages([thing, lead], notes)
            self._known[query] = hits, 2
            return hits, 2
        hits = self.pages([*filter(None, [lead]), *intros, *notes], notes)
        if busy and not sure:
            return hits, sure  # worth asking again later
        self._known[query] = hits, sure
        if len(self._known) > 500:
            self._known.popitem(last=False)
        return hits, sure

    async def _follow(self, query: str, intros: dict[str, str], notes: dict[str, str]) -> str:
        """The article a description leads to: "architect of X" by way of the article on X, or ""."""
        relations = [says for asks, says in RELATIONS if re.search(asks, query, re.I)]
        most = SUPERLATIVE.search(query)
        if not (relations or most):
            return ""
        person = bool(BIRTH.search(query))
        trade = TRADES.search(query)
        texts = [*intros.values(), *notes.values()] if most or not intros else [*intros.values()]
        seen = {*intros}
        thing = ""
        for step in range(self.STEPS):
            found = _related(query, texts, [rf"\b{most[0]}\b"] if most else relations)
            fresh = [name for name in found if name not in seen][:3]
            if not fresh:
                if person and thing:
                    return await self._namesake(thing, trade[0] if trade else "")
                if step == 0 and notes and not intros:
                    fresh = list(notes)[:3]
                else:
                    break
            seen.update(fresh)
            asked = [title for name in fresh for title in (name, f"{name} ({trade[0].lower()})" if trade else name)]
            reply = await self._ask({}, asked[:6])
            if reply is None:
                return ""
            pages = {title: text for title, text in reply[0].items() if not re.search(r"\bmay (?:also )?refer to\b", text)}
            people = [title for title in pages if LIFE.search(pages[title][:600])]
            if most:  # "the longest river in X": the article itself must say so
                pages = {title: text for title, text in pages.items() if _is_most(text, most[0], query)}
                if pages and not person:
                    return next(iter(pages))
                if not relations:
                    return ""
                thing = next(iter(pages), "")
            elif people:
                return people[0]
            elif not person and found and pages:
                return next(iter(pages))
            texts, most = list(pages.values()), None  # next: whom it is named after
        return ""

    async def _namesake(self, thing: str, trade: str) -> str:
        """The person a thing is named after, if the article on it doesn't say: they share a name."""
        reply = await self._ask({"list": "search", "srlimit": 5, "srsearch": f"{trade} {thing}"}, [])
        shared = [title for title in (reply[1] if reply else {}) if _word_set(title) & _word_set(thing) and title != thing]
        reply = await self._ask({}, shared[:4]) if shared else None
        return next((t for t, text in (reply[0] if reply else {}).items() if LIFE.search(text[:600])), "")

    async def _ask(self, more: dict, titles: list[str]) -> tuple[dict[str, str], dict[str, str]] | None:
        """(first paragraphs of these titles, snippets of the articles found), or None if it is busy."""
        if time.monotonic() < self._rest_until:
            return await self._sources(titles)
        asked = {"action": "query", "format": "json", **more}
        if titles:
            asked |= {
                "titles": "|".join(titles), "redirects": 1, "prop": "extracts", "exintro": 1,
                "explaintext": 1, "exlimit": "max",
            }
        try:
            try:
                reply = await self._client.get(self.URL, params=asked, timeout=SLOW_S)
            except httpx.TimeoutException:  # now and then one request hangs
                reply = await self._client.get(self.URL, params=asked, timeout=SLOW_S)
            if reply.status_code != 200:
                wait = reply.headers.get("Retry-After", "")
                self._rest_until = time.monotonic() + (int(wait) if wait.isdigit() else 30)
                return await self._sources(titles)
            found = reply.json().get("query", {})
            order = {page["title"]: page.get("extract", "") for page in found.get("pages", {}).values() if "pageid" in page}
            moved = {item["from"]: item["to"] for key in ("normalized", "redirects") for item in found.get(key, [])}
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            return None
        intros = {}
        for title in titles:  # in the order asked for
            title = moved.get(title, title)
            title = moved.get(title, title)
            if title in order:
                intros[title] = order[title]
        notes = {
            item["title"]: html.unescape(re.sub(r"<[^>]+>", "", item.get("snippet", "")))
            for item in found.get("search", [])
        }
        return intros, notes

    async def _sources(self, titles: list[str]) -> tuple[dict[str, str], dict[str, str]] | None:
        """The same from the articles' own source text, which is served separately."""
        async def one(title: str) -> tuple[str, str]:
            for _ in range(2):
                try:
                    reply = await self._client.get(self.SOURCE, params={"title": title, "action": "raw", "section": 0})
                except httpx.HTTPError:
                    return title, ""
                if reply.status_code != 200:
                    return title, ""
                moved = re.match(r"#redirect\s*\[\[([^\]|#]+)", reply.text, re.I)
                if not moved:
                    return title, _plain(reply.text)
                title = moved[1].strip()
            return title, ""

        found = dict(await asyncio.gather(*map(one, dict.fromkeys(titles))))
        intros = {title: text for title, text in found.items() if text}
        return (intros, {}) if intros else None

    @staticmethod
    def pages(titles: list[str], notes: dict[str, str] | None = None) -> list[Hit]:
        return [Hit(article_url(title), title, (notes or {}).get(title, "")) for title in dict.fromkeys(titles)]


def _titles(query: str) -> list[str]:
    """Names to look for as titles. "Fern Tower Paris" is also tried without its last word."""
    found = [name for name in names(query) if " " in name and not re.fullmatch(r"\d{4} \w+", name)][:2]  # "2020 Census": whose?
    numbered = [found_[0] for name in names(query) if (found_ := re.search(rf"\b{re.escape(name)} \d{{1,3}}(?![\d.,%]|\w)", query))]
    if numbered and not re.search(r"\breleases?\b|\bversions?\b", query, re.I):
        found = [*numbered[:1], *found]  # "Fern 11", one of several of that name
    found += [name.rsplit(" ", 1)[0] for name in found if name.count(" ") > 1]
    if made := re.search(r"\b(?:invent\w*|discover\w*)(?: of)? (?:the |an? )?([a-z]{4,})\b", query):
        found.append(made[1].capitalize())  # "who invented the telephone"
    if found or len(query.split()) > 8:  # a long question that names one word is seldom about that word alone
        return found[:4]
    return [name for name in names(query) if len(name) > 3 and not re.match(r"\d", name)][:1]


def _describes(query: str) -> bool:
    """True if the question describes its subject, as in "designer of X" or "longest river in X"."""
    return bool(SUPERLATIVE.search(query)) or any(re.search(asks, query, re.I) for asks, _ in RELATIONS)


def _says_it(query: str, intros: dict[str, str]) -> str:
    """The article on the thing the question names, if it states what is asked about it."""
    if BIRTH.search(query):
        return ""
    says = [relation for asks, relation in RELATIONS if re.search(asks, query, re.I)]
    named = [title for title in intros if _word_set(title) <= _word_set(query)]
    return next((t for t in named if any(re.search(s, intros[t], re.I) for s in says)), "")


def named_publishers(query: str) -> set[str]:
    """Short names of organisations in the question: "NASA", or "nps" for "National Park Service"."""
    found = {word.lower() for word in re.findall(r"\b[A-Z]{3,6}\b", query)}
    for name in names(query):
        words = [word for word in name.split() if word[0].isupper()]
        if len(words) > 2:
            found |= {"".join(word[0] for word in words[i : i + 3]).lower() for i in range(len(words) - 2)}
    return found


def absent_company(query: str, hits: Sequence[Hit]) -> str:
    """The company a question names, if no page of its own is among the results: "stripe"."""
    if is_encyclopedic(query):
        return ""
    words = [word.lower() for word in names(query) if re.fullmatch(r"[A-Z][a-z]{3,}", word)]
    labels = {label for hit in hits for label in (urlsplit(hit.url).hostname or "").split(".")[-3:-1]}
    return next((word for word in sorted(words, key=query.lower().index) if word not in labels), "") if not labels & set(words) else ""


COMMON = frozenset("bridge tower house museum park building university national river mount lake palace temple station "
                   "center centre royal great city state new saint space telescope observatory memorial".split())


def is_own_site(url: str, query: str, title: str = "") -> bool:
    """True if the site is named after what the question is about: "ferntower.org" for Fern Tower,
    "fern.dorn.edu" at the institute that runs it, or a site with "Fern" in it that calls itself official."""
    labels = (urlsplit(url).hostname or "").lower().removeprefix("www.").split(".")
    special = {w for name in names(query) if " " in name for w in re.findall(r"[a-z0-9]{5,}", name.lower())} - COMMON
    if len(labels) > 2 and labels[-1] in ("edu", "gov", "org") and labels[0] in special:
        return True
    if re.search(r"\bofficial (?:web)?\s?site\b", title, re.I) and any(word in labels[-2] for word in special if len(labels) > 1):
        return True
    if len(labels) > 2 and labels[-2] in ("co", "org", "gov", "ac", "com"):
        labels.pop()
    site = re.sub(r"[^a-z0-9]", "", labels[-2]) if len(labels) > 1 else ""
    for name in names(query):
        subject = "".join(re.findall(r"[a-z0-9]+", name.lower()))
        if " " in name and subject and (
            re.fullmatch(rf"(?:the)?{subject}(?:s|official)?", site) or len(site) >= 7 and subject.startswith(site)
        ):
            return True
    return False


def _dates_event(hit: Hit, query: str) -> int:
    """How many of the asked words, such as "dedication", a result's text puts next to a year."""
    subject = {word.lower() for name in names(query) for word in name.split()}
    stems = {w[:6] for w in re.findall(r"[a-z]{5,}", query.lower())} - {w[:6] for w in subject} - {"histor", "nation", "missio", "offici"}
    if BIRTH.search(query):
        stems = {"born"}
    text = hit.snippet.lower()
    year = r"\b(?:1[5-9]|20)\d\d\b"
    return sum(bool(re.search(rf"{stem}.{{0,120}}{year}|{year}.{{0,160}}{stem}", text, re.S)) for stem in stems)


def _is_from(url: str, publishers: set[str]) -> bool:
    labels = (urlsplit(url).hostname or "").split(".")
    return len(labels) > 1 and labels[-1] in ("gov", "org", "int", "mil") and labels[-2] in publishers


def _plain(source: str) -> str:
    """The sentences of an article's source text, without templates, notes and link marks."""
    text = re.sub(r"<ref[^>]*/>|<ref.*?</ref>|<!--.*?-->", "", source, flags=re.S)
    while (shorter := re.sub(r"\{\{[^{}]*\}\}|\{\|[^{}]*\|\}", "", text)) != text:
        text = shorter
    text = re.sub(r"\[\[(?:File|Image):[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]", "", text)
    return re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]|'{2,}", r"\1", text).strip()


def _is_most(text: str, most: str, query: str) -> bool:
    """True if one sentence calls the subject itself the most, where the question asks about it."""
    asked = _word_set(query) - STOP - {most.lower()}
    for sentence in re.split(r"(?<=[a-z)]\.)\s+|\n", text[:1500]):
        if re.search(rf"\bis (?:\w+ )?the {most}\b", sentence, re.I):
            return len(asked & _word_set(sentence)) >= min(3, len(asked))
    return False


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _related(query: str, texts: list[str], relations: list[str]) -> list[str]:
    """Names from the sentences that state the asked relation, in reading order."""
    asked = _word_set(query)
    found: dict[str, None] = {}
    for says in relations:
        for text in texts:
            for sentence in re.split(r"(?<=[a-z0-9)\]]\.)\s+|\n", _spaced(text[:3000])):
                match = re.search(says, sentence, re.I)
                if not match:
                    continue
                # Names after the word first: "designed by the architect X".
                for part in (sentence[match.start():], sentence[: match.start()]):
                    for name in NAME.findall(part):
                        if 2 <= len(name.split()) <= 5 and not _word_set(name) <= asked:
                            found.setdefault(name)
    return list(found)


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
        supported = item.get("isLts") and (item.get("ltsFrom") or "") <= limit  # it was one on that day
        if item["releaseDate"] <= limit and (supported or not re.search(r"\bLTS\b", query)):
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


LISTED = re.compile(r"\b(?:released?|releases|versions?|series|lts|stable)\b", re.I)


def list_query(query: str) -> str | None:
    """For "newest" and "previous" questions: a search for the list of all releases or editions."""
    subject = re.split(r"[?.]\s", AS_OF.sub(" ", query))[0]
    skip = {"when", "what", "which", "how", "on", "give", "latest", "newest", "find", "the", "previous"}
    named = [w for w in re.findall(r"[A-Za-z][\w+#-]*", subject) if w[0].isupper() and w.lower() not in skip]
    if not named or not NEWEST.search(query):
        return None
    what = "official release notes list of all releases" if LISTED.search(query) else "list of all editions"
    return f"{' '.join(dict.fromkeys(named))} {what}"


class Releases:
    """What a public list of software life cycles knows about a product."""

    URL = "https://endoflife.date/api/v1/products/{}/"
    DATA = "https://www.wikidata.org/w/api.php"
    KEEP_S = 6 * 3600

    def __init__(self, client: httpx.AsyncClient):
        self._client = client
        self._known: dict[str, tuple[float, Product]] = {}
        self._all: list | None = None

    async def product(self, query: str) -> Product | None:
        """The product a "newest release" question names. Never raises."""
        if not re.search(r"\b(?:releases?|released|series|versions?|LTS)\b", query):
            return None
        found = names(AS_OF.sub(" ", query))[:4]
        for name in found[:3]:
            subject = " ".join(w for w in name.split() if w not in ("LTS", "Newest", "Latest", "Previous"))
            if subject and (product := await self._look_up(subject)):
                return product
        words = {word.lower() for name in found for word in re.findall(r"[A-Za-z][\w+#.]*", name)} - {"lts", "release", "official"}
        for key, label, known in await self._list():  # "Fedora Linux", "Java JDK": by all words of a name in the list
            if any(name and name <= words for name in known) and (product := await self._look_up(key)):
                return replace(product, name=label)
        by_major = bool(re.search(r"\bmajor\b", query, re.I))
        for name in found[:2]:
            subject = " ".join(w for w in name.split() if w not in ("LTS", "Newest", "Latest", "Previous"))
            if len(subject) > 1 and (product := await self._in_wikidata(subject, by_major)):
                return product
        return None

    async def _in_wikidata(self, name: str, by_major: bool) -> Product | None:
        """A product from the free encyclopedia's data, which lists versions and their days."""
        key = f"wikidata {name.lower()} {by_major}"
        if key in self._known:
            return self._known[key][1]
        try:
            asked = {"action": "wbsearchentities", "search": name, "language": "en", "format": "json", "limit": 3}
            items = (await self._client.get(self.DATA, params=asked)).json()["search"]
            replies = await asyncio.gather(*(self._client.get(self.DATA, params={
                "action": "wbgetentities", "ids": item["id"], "props": "claims", "format": "json"}) for item in items))
            for item, reply in zip(items, replies):
                claims = reply.json()["entities"][item["id"]]["claims"]
                if series := _series(claims.get("P348", []), by_major):
                    sites = [claim["mainsnak"]["datavalue"]["value"] for claim in claims.get("P856", []) if "datavalue" in claim["mainsnak"]]
                    home = urlsplit(sites[0]).hostname or "" if sites else ""
                    shared = HOSTING & set(home.split("."))
                    product = Product(name, "" if shared else ".".join(home.split(".")[-2:]), series)
                    self._known[key] = (time.monotonic(), product)
                    return product
        except (httpx.HTTPError, ValueError, KeyError, IndexError, AttributeError, TypeError):
            pass
        return None

    async def _list(self) -> list[tuple[str, str, list[set[str]]]]:
        """(key, label, the words of each of its names) of every product, longest names first."""
        if self._all is None:
            try:
                reply = await self._client.get(self.URL.format("").rstrip("/") + "/")
                found = reply.json()["result"]
                self._all = sorted((
                    (item["name"], item["label"], [set(re.findall(r"[a-z][\w+#.]*", name.lower().replace("-", " ")))
                                                   for name in (item["label"], item["name"], *item["aliases"])])
                    for item in found), key=lambda item: -max(map(len, item[2])))
            except (httpx.HTTPError, ValueError, KeyError, AttributeError, TypeError):
                return []
        return self._all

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


def _series(claims: list[dict], by_major: bool) -> tuple[dict, ...]:
    """The first day of each series, from dated versions such as 5.7 or 5.7.0; trial versions don't count."""
    first: dict[str, str] = {}
    for claim in claims:
        version = str(claim["mainsnak"].get("datavalue", {}).get("value", "")).lstrip("v")
        days = [value["datavalue"]["value"]["time"][1:11] for value in claim.get("qualifiers", {}).get("P577", []) if "datavalue" in value]
        parts = version.split(".")
        if not re.fullmatch(r"\d+(?:\.\d+){0,3}", version) or not days or days[0].endswith("-00"):
            continue
        if any(int(part) for part in parts[1 if by_major else 2 :]):
            continue  # a later one of its series
        name = parts[0] if by_major else ".".join(parts[:2])
        first[name] = min(days[0], first.get(name, days[0]))
    return tuple({"name": name, "releaseDate": day} for name, day in first.items())


def _numbers(version: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", version))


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


_told: OrderedDict[str, tuple[Hit, ...]] = OrderedDict()  # what the web search answered, in its own order
_copies: OrderedDict[tuple[str, str], str] = OrderedDict()  # (page, ID): a passage shown from the web search


def _remember(query: str, hits: Sequence[Hit]) -> None:
    _told.setdefault(query, tuple(hits))  # the first search, not one kept to a site
    for hit in hits:
        _passages.setdefault((_page(hit.url), query), hit.snippet)
    for kept, most in ((_passages, 5000), (_told, 500)):
        while len(kept) > most:
            kept.popitem(last=False)


def passage(url: str, query: str) -> str:
    """The passage for which the web search gave this page to this question, or ""."""
    return _passages.get((_page(url), query), "")


CHATTER = re.compile(
    r"(?:^|\.)(?:youtube|facebook|instagram|tiktok|threads|linkedin|reddit|quora|scribd|pinterest|x|twitter)\.(?:com|net)$")


def is_question(query: str) -> bool:
    """True for a full question or request, not for a few search words."""
    return "?" in query or bool(re.match(r"(?:who|what|which|when|where|how|did|does|do|is|are|was|were|can|give|find|name)\b", query, re.I))


def told(query: str) -> list[Hit]:
    """The web search's own first results, without posts and videos."""
    return [hit for hit in _told.get(query, ()) if hit.snippet and not CHATTER.search(urlsplit(hit.url).hostname or "")][:6]


def keep_copy(url: str, text: str) -> str:
    """Remember a passage shown for a page, so that /open finds it again. Returns its ID."""
    slice_id = "w-" + hashlib.sha256(text.encode()).hexdigest()[:10]
    _copies[_page(url), slice_id] = text
    while len(_copies) > 5000:
        _copies.popitem(last=False)
    return slice_id


def copied(url: str, slice_id: str) -> str:
    return _copies.get((_page(url), slice_id), "")


_official: OrderedDict[str, set[str]] = OrderedDict()  # the release's own pages, by question


def is_official_page(url: str, query: str) -> bool:
    """True for the asked release's own page, at any address of it: it is right even if it opens slowly."""
    def place(address: str) -> tuple:
        parts = urlsplit(address)
        return parts.hostname, [step for step in parts.path.split("/") if step][-2:]

    return any(place(url) == place(own) for own in _official.get(query, ()))


def certain_pages(query: str) -> tuple[Hit, ...]:
    """Pages the query surely means, by address or found in a register by an earlier search."""
    return _certain.get(query) or known_pages(query)


def _keep(query: str, hits: list[Hit]) -> list[Hit]:
    _certain[query] = tuple(hits)
    if len(_certain) > 500:
        _certain.popitem(last=False)
    return hits


class WithSources:
    """A web search provider that asks free sources first and pays for a search only if they fail."""

    def __init__(self, web, transport: httpx.AsyncBaseTransport | None = None):
        self.web = web
        self._client = httpx.AsyncClient(
            transport=transport, timeout=EXTRA_S, headers=AGENT, trust_env=False, follow_redirects=False,
            event_hooks={"request": [_say_who]},
        )
        self._guarded = None if transport else GuardedClient(frozenset(), HEDGE_S)
        self._encyclopedia = Encyclopedia(self._client)
        self._releases = Releases(self._client)
        self._registers = Registers(self._client)

    def warm(self) -> None:
        """Call once when the server starts, inside its event loop."""
        self._registers.warm()

    async def aclose(self) -> None:
        await self._registers.aclose()
        if self._guarded:
            await self._guarded.aclose()
        await self._client.aclose()
        await self.web.aclose()

    async def search(self, query: str, limit: int, max_age_days: int | None) -> list[Hit]:
        """Free sources, then the web if they don't settle it. Fails only if nothing helps."""
        began = time.monotonic()
        if known := await self._existing(known_pages(query)):
            return _keep(query, known)
        if as_of(query):
            return await self._newest(query, limit, began)
        if two := two_releases(query):
            pages, found = await self._both_releases(*two, limit)
            if pages:
                return _keep(query, pages)
            if found:
                return _unique(found, None)
        free = asyncio.create_task(self._free(query))
        web = None
        try:
            await asyncio.wait([free], timeout=HEDGE_S)
            if not (free.done() and free.result()[1]):
                web = asyncio.create_task(self._web(query, limit, max_age_days))
                await asyncio.wait([free], timeout=EXTRA_S - HEDGE_S + MORE_S * _describes(query))
            articles, sure = free.result() if free.done() else ([], False)
            if sure:
                if BIRTH.search(query) and (prize := await self._registers.prize_page(sure[0].url)):
                    return _keep(query, [*sure[:1], prize])
                publishers = named_publishers(query)
                full = is_question(query)
                named = (  # a thing that may have a site of its own: not a person's birth, nor a season's table
                    ENCYCLOPEDIA_HOST in sure[0].url and any(" " in name for name in names(query))
                    and not BIRTH.search(query) and not seasons(query))
                if seasons(query):  # the results on the site of the series itself belong next to the article
                    found, _ = await (web or self._web(results_query(query), limit, max_age_days))
                    _remember(query, found)
                    own = [hit for hit in found if is_results_page(hit, query)]
                    return _keep(query, [*sure, *own[:1]])
                if publishers and not _is_from(sure[0].url, publishers) or named or full:
                    found, _ = await (web or self._web(query, limit, max_age_days))  # its own page belongs next to the article
                    own = [hit for hit in found if _is_from(hit.url, publishers) or named and is_own_site(hit.url, query, hit.title)]
                    if re.search(r"\b(?:year|when|date)\b", query, re.I):
                        own.sort(key=lambda hit: -_dates_event(hit, query))  # the page that says it, not just the first
                    if BIRTH.search(query):  # a page on the thing may not say when its namesake was born
                        own = [hit for hit in own if _dates_event(hit, query)]
                    own.sort(key=lambda hit: not _is_from(hit.url, publishers))  # the organisation asked for first
                    own = {urlsplit(hit.url).hostname: hit for hit in reversed(own)}  # the best one of each site
                    own = list(reversed(own.values()))[:1 if full else 2]
                    kept = [*sure[: 2 if full else 3], *own]
                    return _keep(query, list({hit.url: hit for hit in kept}.values()))
                return _keep(query, sure) and articles
            found, failure = await web
            company, rest = said_by(query)
            if found and company:  # its documentation says it, more likely than a blog
                left = TOTAL_S - (time.monotonic() - began)
                own, _ = await self._within(
                    self._web(rest, limit, max_age_days, *manual_sites(company, found)), left, ([], None))
                found = own[:5] + found
            elif found and (company := absent_company(query, found)):
                own, _ = await self._web(query, limit, max_age_days, *(f"{company}.{end}" for end in ("com", "org", "io", "dev")))
                found = own[:5] + found
        finally:
            for task in filter(None, (free, web)):
                task.cancel()
        if articles:
            people = named_by_results(query, found)
            if trade := TRADES.search(query):  # several people may share the name
                people = [title for name in people[:2] for title in (f"{name} ({trade[0].lower()})", name)] + people[2:]
            found = Encyclopedia.pages(people) + articles + found
        return _unique(found, failure)

    async def _both_releases(self, product: str, one: str, other: str, limit: int) -> tuple[list[Hit], list[Hit]]:
        """The product's own pages on two versions, if both are there, and all that was found."""
        lists = await asyncio.gather(*(self._web(f"{product} {v} release date", limit, None) for v in (one, other)))
        found = [hit for hits, _ in lists for hit in hits]
        pages = [_release_page(found, product, version) for version in (one, other)]
        if any(pages) and not all(pages):  # its address usually differs only in the number
            have, missing = (one, other) if pages[0] else (other, one)
            page = pages[0] or pages[1]
            for mark in ("", ".", "-", "_"):
                url = page.url.replace(have.replace(".", mark), missing.replace(".", mark))
                if url != page.url and await self._existing([Hit(url, "")], strict=True, found=True):
                    pages[pages.index(None)] = Hit(url, f"{product} {missing}")
                    break
        return (pages if all(pages) else []), found

    async def _free(self, query: str) -> tuple[list[Hit], list[Hit]]:
        """Pages from the registers or the encyclopedia, and those of them that surely answer."""
        by_age = NOBEL.search(query) and AGE_RECORD.search(query)  # the prize's own list has every birth date
        if (by_age or not RECORD.search(query)) and (exact := await self._registers.find(query)):
            return exact, exact
        if season := await self._existing(Encyclopedia.pages(seasons(query)), strict=True):
            return season[:1], season[:1]
        if not is_encyclopedic(query):
            return [], []
        if not _describes(query) and not BIRTH.search(query):
            # A question about a named thing: its own article, without asking the search.
            titles = sorted(_titles(query), key=lambda title: (query.index(title), -len(title)))
            titles = [title for title in titles if query.index(title) == query.index(titles[0])]
            if named := await self._existing(Encyclopedia.pages(titles), strict=True):
                return named[:1], named[:1]
        articles, sure = await self._encyclopedia.search(query)
        return articles, articles[: int(sure)]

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

    @staticmethod
    async def _within(work, seconds: float, otherwise):
        try:
            async with asyncio.timeout(seconds):
                return await work
        except TimeoutError:
            return otherwise

    async def _web(
        self, query: str, limit: int, age: int | None, *sites: str
    ) -> tuple[list[Hit], EngineError | None]:
        """What a paid search finds, kept to one site if it can do that, or why it failed."""
        web, more = self.web, {}
        for one in (self.web, getattr(self.web, "primary", None)):  # a search with a backup hides the first one
            if any(sites) and one and "sites" in inspect.signature(one.search).parameters:
                web, more = one, {"sites": [site for site in sites if site]}
        try:
            found = await web.search(query, limit, age, **more)
        except EngineError as exc:
            return [], exc
        found = [replace(hit, url=_without_extras(hit.url)) for hit in found]
        _remember(query, found)
        found = [hit for hit in [*found, *_originals(found)] if not DATA.search(hit.url)]
        return await self._english(query, found), None

    async def _english(self, query: str, hits: list[Hit]) -> list[Hit]:
        """The same results, with a translated page replaced by the English one if there is one."""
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

    async def _newest(self, query: str, limit: int, began: float) -> list[Hit]:
        """The announcement of the exact release that was newest, or a list of all releases."""
        product = await self._within(self._releases.product(query), EXTRA_S, None)
        found, failure = [], None
        release = find_release(query, product, []) if product else None
        if not release:
            asked = [query] if product else [query, list_query(query)]
            replies = await asyncio.gather(*(self._web(q, limit, None) for q in asked if q))
            found = [hit for hits, _ in replies for hit in hits]
            failure = replies[0][1]
            release = find_release(query, product, found) if product else None
        if release:
            month = date.fromisoformat(release.day).strftime(" %B %Y") if release.day else ""
            version = release.version if release.day else f"{release.version}.0"
            left = TOTAL_S - (time.monotonic() - began)
            own, failure = await self._within(
                self._web(f"{release.name} {version} released{month} announcement", limit, None, release.site),
                left, ([], failure),
            )
            notes = [Hit(url, f"{release.name} {release.version} release notes") for url in release.pages]
            found = [*notes, *own, *found]
            _official[query] = {hit.url for hit in notes}
            while len(_official) > 500:
                _official.popitem(last=False)
        return _unique(found, failure)


def _unique(hits: list[Hit], failure: EngineError | None) -> list[Hit]:
    if failure and not hits:
        raise failure
    unique: dict[str, Hit] = {}
    for hit in hits:
        if hit.url not in unique or not unique[hit.url].snippet:
            unique[hit.url] = hit
    return list(unique.values())
