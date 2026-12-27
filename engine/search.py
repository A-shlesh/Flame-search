"""Find candidate pages: a site's own search, or an open-web provider.

    hits = await site_search(fetcher, search_url, query, account)
    hits = await provider.search(query, limit, max_age_days)

To add a provider, write a class with `search` and `aclose` and list it in PROVIDERS.
Providers get the query and age limit only; account details must never reach them.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Sequence
from datetime import date, timedelta
from itertools import zip_longest
from typing import Protocol
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit

import httpx
from selectolax.lexbor import LexborHTMLParser

from .config import Settings
from .extract import parse_date, visible_date
from .fetch import Fetcher, check_url
from .models import Account, EngineError, FetchedPage, Hit
from .sources import STOP, WithSources, names

MAX_HITS = 50
BUSY_S = 0.7  # how long to wait before asking a busy web search once more


class WebProvider(Protocol):
    async def search(self, query: str, limit: int, max_age_days: int | None) -> list[Hit]: ...

    async def aclose(self) -> None: ...


# --- open web -------------------------------------------------------------------------


class TavilyProvider:
    URL = "https://api.tavily.com/search"

    def __init__(self, api_key: str, transport: httpx.AsyncBaseTransport | None = None):
        self._key = api_key
        self._client = httpx.AsyncClient(
            transport=transport, timeout=10.0, trust_env=False, follow_redirects=False
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def search(
        self, query: str, limit: int, max_age_days: int | None, sites: Sequence[str] = ()
    ) -> list[Hit]:
        if not self._key:
            raise EngineError("internal", "Web search is not set up: TAVILY_API_KEY is missing.")
        body = {"query": query, "max_results": min(limit, 20), "include_published_date": True}
        if sites:
            body["include_domains"] = list(sites)
        if max_age_days:
            days = min(max_age_days, 36500)
            body["start_date"] = (date.today() - timedelta(days=days)).isoformat()
        try:
            headers = {"Authorization": f"Bearer {self._key}"}
            response = await self._client.post(self.URL, json=body, headers=headers)
            if response.status_code == 429:  # too many searches this minute
                await asyncio.sleep(BUSY_S)
                response = await self._client.post(self.URL, json=body, headers=headers)
        except (httpx.HTTPError, UnicodeError):
            # "from None": the original error can hold the request, and so the key.
            raise EngineError("internal", "The web search provider did not respond.") from None
        if response.status_code != 200:
            raise EngineError(
                "internal", f"The web search provider answered HTTP {response.status_code}."
            )
        try:
            return _hits_from_json(response.json(), self.URL)
        except ValueError:
            raise EngineError("internal", "The web search provider sent a bad reply.") from None


PROVIDERS: dict[str, Callable[[Settings], WebProvider]] = {
    "tavily": lambda settings: TavilyProvider(settings.tavily_api_key),
}


def make_provider(settings: Settings) -> WebProvider:
    try:
        web = PROVIDERS[settings.search_provider](settings)
    except KeyError:
        known = ", ".join(sorted(PROVIDERS))
        raise SystemExit(f"Unknown SEARCH_PROVIDER. Known providers: {known}") from None
    from .you_search import with_backup  # it needs this module first

    return WithSources(with_backup(web))


# --- one site's own search --------------------------------------------------------------


def build_search_url(search_url: str, query: str) -> str:
    """Put the query in a placeholder, in an empty parameter, or in a new `q` parameter."""
    for placeholder in ("{query}", "{q}", "{searchTerms}", "%s"):
        if placeholder in search_url:
            return search_url.replace(placeholder, quote(query, safe=""))
    parts = urlsplit(search_url)
    params = parse_qsl(parts.query, keep_blank_values=True)
    empty = next((i for i, (_, value) in enumerate(params) if not value), None)
    if empty is not None:
        params[empty] = (params[empty][0], query)
    elif not any(name in ("q", "query", "s", "search") for name, _ in params):
        params.append(("q", query))
    return parts._replace(query=urlencode(params)).geturl()


async def site_search(
    fetcher: Fetcher, search_url: str, query: str, account: Account | None
) -> list[Hit]:
    """The site's results for the query, mixed with those for its other number, such as "ovens"."""
    check_url(search_url)
    other = other_number(query) if not account else None
    if not other:
        return await _site_results(fetcher, search_url, query, account)
    main, more = await asyncio.gather(
        _site_results(fetcher, search_url, query, account),
        _site_results(fetcher, search_url, other, account),
        return_exceptions=True,
    )
    if isinstance(main, BaseException):
        raise main
    if isinstance(more, BaseException):
        return main
    pairs = [hit for pair in zip_longest(main, more) for hit in pair if hit]
    return list({hit.url: hit for hit in reversed(pairs)}.values())[::-1][:MAX_HITS]


def other_number(query: str) -> str | None:
    """The query's own words with the last one made plural or singular. Simple searches need the exact form."""
    words = [w for w in re.findall(r"[\w'’-]+", query) if w.lower() not in STOP]
    if not 1 < len(words) <= 8 or not re.fullmatch(r"[a-z]{4,}", words[-1]):
        return None
    last = words[-1]
    words[-1] = last[:-1] if last.endswith("s") and not last.endswith("ss") else last + "s"
    return " ".join(words)


async def _site_results(
    fetcher: Fetcher, search_url: str, query: str, account: Account | None
) -> list[Hit]:
    page = await fetcher.fetch(build_search_url(search_url, query), account)
    if page.status in (404, 410):
        raise EngineError("not_found", "The site's search page was not found.")
    if page.status >= 400:
        raise EngineError("blocked", f"The site's search answered HTTP {page.status}.")
    if page.content_type.endswith("json") or page.text.lstrip()[:1] in ("{", "["):
        try:
            return _hits_from_json(json.loads(page.text), page.url)
        except ValueError:
            pass
    return _hits_from_html(page)


def _first(item: dict, *names: str) -> str:
    return next((v for n in names if isinstance(v := item.get(n), str) and v.strip()), "")


def _result_date(item: dict) -> str | None:
    fields = ("dateModified", "updated_at", "updated", "published_date", "datePublished", "date", "published")
    for field in fields:
        stamp = parse_date(_first(item, field))
        if stamp and stamp <= date.today().isoformat():
            return stamp
    return None


def _hits_from_json(data, base_url: str) -> list[Hit]:
    if isinstance(data, dict):
        lists = (data.get(k) for k in ("results", "items", "hits", "data", "pages", "documents"))
        data = next((v for v in lists if isinstance(v, list)), [])
    hits = []
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict):
            continue
        hits.append(
            Hit(
                url=_first(item, "url", "link", "href", "path"),
                title=_first(item, "title", "name", "heading"),
                snippet=_first(item, "content", "snippet", "description", "summary", "excerpt"),
                date=_result_date(item),
            )
        )
    return _clean(hits, base_url)


def _hits_from_html(page: FetchedPage) -> list[Hit]:
    """Links outside the page's navigation, each with the text around it as a snippet."""
    tree = LexborHTMLParser(page.text)
    for node in tree.css("nav, header, footer, script, style, noscript, template, [hidden]"):
        node.decompose()
    hits = []
    for link in (tree.css_first("main") or tree).css("a[href]"):
        title = " ".join(link.text(separator=" ").split())
        box = link.parent
        # Climb to the result's own box: stop before one that holds other links' headings.
        while box and box.parent and box.tag not in ("li", "article", "tr", "section", "dd"):
            if box.parent.tag in ("body", "main", "ul", "ol", "tbody"):
                break
            if len(box.parent.css("a[href]")) > 3:
                break
            box = box.parent
        snippet = " ".join(box.text(separator=" ").split())[:1000] if box else ""
        stamp = box.css_first("time[datetime]") if box else None
        hits.append(
            Hit(
                link.attributes.get("href") or "",
                title,
                snippet,
                visible_date(snippet) or (parse_date(stamp.attributes["datetime"]) if stamp else None),
            )
        )
    here = page.url.split("?")[0]
    return [h for h in _clean(hits, page.url) if h.url.split("?")[0] != here]


def _clean(hits: list[Hit], base_url: str) -> list[Hit]:
    """Absolute, valid, unique URLs with a title, in their original order."""
    found: dict[str, Hit] = {}
    for hit in hits:
        try:
            url = check_url(urljoin(base_url, hit.url.strip())) if hit.url.strip() else ""
        except (EngineError, ValueError):
            continue
        if url and url not in found and len(url) <= 2000:
            title = (hit.title.strip() or urlsplit(url).hostname or url)[:300]
            found[url] = Hit(url, title, hit.snippet, hit.date)
        if len(found) >= MAX_HITS:
            break
    return list(found.values())


# --- role searches ---

ROLE_TOPICS = (
    ({"finance", "financial", "accountant", "procurement"}, ("cost pricing billing",)),
    ({"engineer", "engineering", "developer"}, ("API limits quotas", "quotas maximum size reference")),
    ({"security", "auditor", "cybersecurity"}, ("security overview isolation patching",)),
)


def known_topics(role: str | None) -> tuple[str, ...]:
    """What the job types in the table above look for, or ()."""
    words = set(re.findall(r"\w+", (role or "").lower()))
    return next((topics for jobs, topics in ROLE_TOPICS if words & jobs), ())


COMPANIONS = (  # a second look for a page the first search misses, and the word that marks it
    (ROLE_TOPICS[1][0], "memory limits per CPU configuration", "memory"),
    (ROLE_TOPICS[2][0], "data encryption at rest", "encryption"),
)


def companion(role: str | None) -> tuple[str, str]:
    """What else a job type needs to know, as search words and the word its page is named after."""
    words = set(re.findall(r"\w+", (role or "").lower()))
    return next(((query, word) for jobs, query, word in COMPANIONS if words & jobs), ("", ""))


def role_topics(role: str | None) -> tuple[str, ...]:
    if topics := known_topics(role):
        return topics
    meaningful = [w for w in re.findall(r"\w+", (role or "").strip())
                  if w.lower() not in {"a", "an", "the", "of", "and", "for", "in", "to", "as"}]
    return (" ".join(meaningful),) if meaningful else ()


def _result_key(url: str) -> str:
    parts = urlsplit(url)
    params = parse_qsl(parts.query, keep_blank_values=True)
    kept = []
    for name, value in params:
        lower = name.lower()
        if lower in {"refer", "ref", "gclid", "fbclid", "_sp"} or lower.startswith("utm_"):
            continue
        # Some static PDF links carry an empty random cache-buster before the page fragment.
        if (parts.path.lower().endswith(".pdf") and not value and len(name) >= 10
                and name.isalnum() and any(c.isdigit() for c in name)):
            continue
        kept.append((name, value))
    query = urlencode(kept) if kept != params else parts.query
    return parts._replace(query=query, fragment="").geturl()


async def search_for_role(lookup, query: str, role: str | None, timeout: float = 4.0) -> list[Hit]:
    """Run each variant through the caller's selected source and fuse its positions."""
    async def timed(q: str):
        try:
            async with asyncio.timeout(timeout):
                return await lookup(q)
        except TimeoutError:
            raise EngineError("internal", "Search timed out.") from None

    queries = [query, *(f"{query} {topic}" for topic in role_topics(role))]
    if known_topics(role) and (subject := " ".join(names(query))):
        # The product and what the job needs are enough: "launch review" says little to a search.
        queries = [f"{subject} {known_topics(role)[0]}"]
        if more := companion(role)[0]:
            queries.append(f"{subject} {more}")
    lists = await asyncio.gather(*(timed(q) for q in queries), return_exceptions=True)
    if all(isinstance(result, EngineError) and result.code == "internal" for result in lists):
        lists = await asyncio.gather(timed(query), return_exceptions=True)  # one more try
    hits = {}
    scores = {}
    for result in lists:
        if isinstance(result, Exception):
            continue
        seen = set()
        for position, hit in enumerate(result, 1):
            key = _result_key(hit.url)
            if key not in hits or hit.url == key:
                hits[key] = hit
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0) + 1 / (60 + position)
    if all(isinstance(result, Exception) for result in lists):
        raise lists[0]
    return [hits[url] for url in sorted(hits, key=scores.get, reverse=True)][:MAX_HITS]
