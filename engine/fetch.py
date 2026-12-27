"""Fetch pages over HTTP. Owns redirects, address checks, encoding, limits and cache.

    page = await Fetcher().fetch(url, account)

Hooks: pass a `Renderer` (browser) or an `Authenticator` (login) to Fetcher.
"""

from __future__ import annotations

import asyncio
import codecs
import hashlib
import hmac
import ipaddress
import os
import re
import socket
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import partial
from typing import Protocol
from urllib.parse import parse_qsl, urljoin, urlsplit

import httpcore
import httpx
from selectolax.lexbor import LexborHTMLParser

from .models import Account, EngineError, FetchedPage
from .safety import LOGIN_PROMPT, LOGIN_WALL, SHORT_PAGE_CHARS

MAX_BYTES = 10_000_000
MAX_REDIRECTS = 8
MAX_PAGES = 50
CONNECT_TIMEOUT_S = 5.0
DNS_RETRY_S = 1.0  # a lost DNS packet costs 5 seconds unless we ask again
READ_TIMEOUT_S = 7.0  # the longest silence we accept
ANSWER_TIMEOUT_S = 8.0  # from the first connection to the final page's headers, redirects included
LATER_PAGES_S = 6.0  # for joining pages 2, 3 and so on
MAX_REFRESH_BYTES = 5000  # a page that only sends you elsewhere is tiny
CACHE_TTL_S = 120.0
CACHE_MAX_BYTES = 64_000_000
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; AgentSearch/0.1)",
    "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,application/json;q=0.8,*/*;q=0.5",
    "Accept-Language": "en;q=0.9,*;q=0.5",
    "Accept-Encoding": "gzip, deflate",
}
PDF = "application/pdf"
TEXT_TYPES = ("application/json", "application/xhtml+xml", "application/xml")


class Renderer(Protocol):
    """Hook: load pages that need a browser. Must apply the same address checks."""

    def wants(self, page: FetchedPage) -> bool: ...

    async def render(self, url: str, account: Account | None) -> FetchedPage: ...


class Authenticator(Protocol):
    """Hook: log in with username and password and return a Cookie header value.

    Called only for the site the account belongs to. Must apply the same address checks.
    """

    async def cookie_for(self, account: Account) -> str: ...


class BlockedAddress(Exception):
    pass


def is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    if ip.version == 6:
        embedded = ip.ipv4_mapped or ip.sixtofour
        if embedded is None and ip in ipaddress.ip_network("64:ff9b::/96"):  # NAT64
            embedded = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if embedded is not None:
            return is_public(str(embedded))
    return ip.is_global and not ip.is_multicast


# Its own threads, so abandoned page reads can't hold up new connections.
_lookups = ThreadPoolExecutor(32, "lookup")


async def _lookup(host, port):
    """Resolve a host, asking again while there is no answer. The first answer wins."""
    asks = []
    try:
        for wait in (DNS_RETRY_S, DNS_RETRY_S, None):
            asks.append(asyncio.get_running_loop().run_in_executor(
                _lookups, partial(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
            ))
            done, _ = await asyncio.wait(
                asks, timeout=wait, return_when=asyncio.FIRST_COMPLETED
            )
            if done:
                return done.pop().result()
    finally:
        for ask in asks:
            ask.cancel()


class GuardedBackend(httpcore.AsyncNetworkBackend):
    """Resolve, check and connect in one step, so DNS can't change after the check.

    Every connection goes through here, including those made for redirects.
    """

    def __init__(self, test_allow: frozenset[tuple[str, int]]):
        self._inner = httpcore.AnyIOBackend()
        self._test_allow = test_allow

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        try:
            async with asyncio.timeout(timeout):
                found = await _lookup(host, port)
        except TimeoutError as exc:
            raise httpcore.ConnectTimeout("DNS lookup timed out") from exc
        except (OSError, UnicodeError) as exc:
            raise httpcore.ConnectError("Host could not be resolved") from exc
        addresses = list(dict.fromkeys(item[4][0] for item in found))
        if (host, port) not in self._test_allow and not all(map(is_public, addresses)):
            raise BlockedAddress
        failure: Exception = httpcore.ConnectError("Host has no address")
        end = time.monotonic() + (timeout or CONNECT_TIMEOUT_S)
        for address in addresses:
            # Every address but the last gets half the time left, so a dead one can't use it all.
            left = max(0.1, end - time.monotonic()) / (1 if address == addresses[-1] else 2)
            try:
                return await self._inner.connect_tcp(
                    address, port, left, local_address, socket_options
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                failure = exc
        raise failure

    async def connect_unix_socket(self, *args, **kwargs):
        raise BlockedAddress

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


def _origin(url: str) -> tuple[str, str, int]:
    parts = urlsplit(url)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return parts.scheme, (parts.hostname or "").lower(), port


def account_applies(account: Account | None, requested_url: str, target_url: str) -> bool:
    """Whether account details may be sent to target_url.

    They belong to login_url's origin, or to the requested page's origin when there is no
    login_url. An http to https upgrade on the same host is the only change allowed.
    """
    if account is None:
        return False
    home = _origin(urljoin(requested_url, account.login_url))
    target = _origin(target_url)
    return target == home or (
        home[0] == "http" and home[2] == 80 and target == ("https", home[1], 443)
    )


def check_url(url: str) -> str:
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - raises on a bad port
        httpx.URL(url)
    except (ValueError, httpx.InvalidURL) as exc:
        raise EngineError("unsupported", "The URL is not valid.") from exc
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise EngineError("unsupported", "Only http and https URLs are supported.")
    if parts.username or parts.password:
        raise EngineError("unsupported", "URLs with embedded credentials are not supported.")
    return parts._replace(fragment="").geturl()


def decode(body: bytes, content_type_header: str, truncated: bool = False) -> str:
    """BOM, then the HTTP charset, then the page's own charset, then UTF-8, then cp1252."""
    for bom, name in (
        (codecs.BOM_UTF8, "utf-8-sig"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
    ):
        if body.startswith(bom):
            return body.decode(name, "replace")
    declared = re.search(r"charset\s*=\s*[\"']?([\w.:-]+)", content_type_header, re.I)
    name = declared.group(1) if declared else None
    if name is None:
        meta = re.search(rb"<meta[^>]+charset\s*=\s*[\"']?([\w.:-]+)", body[:4096], re.I)
        name = meta.group(1).decode("ascii", "ignore") if meta else None
    if name:
        try:
            codec = codecs.lookup(name).name
            # Browsers read Latin-1 and ASCII labels as Windows-1252.
            codec = "cp1252" if codec in ("iso8859-1", "ascii") else codec
            return body.decode(codec, "replace")
        except (LookupError, UnicodeError):
            pass
    try:
        return codecs.getincrementaldecoder("utf-8")().decode(body, final=not truncated)
    except UnicodeDecodeError:
        return body.decode("cp1252", "replace")


_fresh = ContextVar("fresh_read", default=False)


@contextmanager
def fresh_read():
    """Bypass the HTTP cache for this task without affecting concurrent readers."""
    token = _fresh.set(True)
    try:
        yield
    finally:
        _fresh.reset(token)


class _Cache:
    """In memory only. Keys hold a keyed hash of the account, never its values."""

    def __init__(self, ttl_s: float, max_bytes: int):
        self._ttl, self._max = ttl_s, max_bytes
        self._salt = os.urandom(32)
        self._items: OrderedDict[tuple[str, str], tuple[float, int, FetchedPage]] = OrderedDict()
        self._size = 0

    def key(self, url: str, account: Account | None) -> tuple[str, str]:
        if account is None:
            return url, ""
        values = "\0".join(
            (account.username, account.password, account.login_url, account.cookie)
        )
        return url, hmac.new(self._salt, values.encode(), hashlib.sha256).hexdigest()

    def get(self, key) -> FetchedPage | None:
        item = self._items.get(key)
        if item is None:
            return None
        if time.monotonic() - item[0] > self._ttl:
            self._drop(key)
            return None
        self._items.move_to_end(key)
        return item[2]

    def put(self, key, page: FetchedPage) -> None:
        self._drop(key)
        size = len(page.text) + len(page.raw)
        if size > self._max:
            return
        self._items[key] = (time.monotonic(), size, page)
        self._size += size
        while self._size > self._max:
            self._drop(next(iter(self._items)))

    def _drop(self, key) -> None:
        item = self._items.pop(key, None)
        if item:
            self._size -= item[1]


# --- guarded transport ---


class GuardedClient(httpx.AsyncHTTPTransport):
    def __init__(self, test_allow, timeout_s):
        self.timeout = httpx.Timeout(
            timeout_s, connect=CONNECT_TIMEOUT_S, read=min(timeout_s, READ_TIMEOUT_S)
        )
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=httpx.create_ssl_context(trust_env=False),
            max_connections=50,
            max_keepalive_connections=20,
            keepalive_expiry=15.0,
            network_backend=GuardedBackend(test_allow),
        )

    @asynccontextmanager
    async def stream(self, method, url, *, headers, content=None, cookies=None):
        # Use the transport directly so HTTPX doesn't log private URLs or retain cookies.
        request = httpx.Request(
            method, url, headers=HEADERS | headers, content=content,
            extensions={"timeout": self.timeout.as_dict()},
        )
        if cookies is not None:
            cookies.set_cookie_header(request)
        try:
            response = await self.handle_async_request(request)
        except (httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError):
            if method != "GET":
                raise
            response = await self.handle_async_request(request)  # the site closed an idle connection
        try:
            response.request = request
            if cookies is not None:
                cookies.extract_cookies(response)
            yield response
        finally:
            await response.aclose()


# --- page state and pagination ---


BOT_CHECK = re.compile(
    r"just a moment\W*|cookies must be enabled|(?:checking|verifying) (?:you|your browser)\b.*"
    r"|verify (?:that )?you are (?:a )?human\b.*|are you a robot\b.*|making sure (?:that )?you(?:'|’)?(?:re| are) not a bot\b.*", re.I
)


def _inspect(page):
    if not 200 <= page.status < 300 or page.content_type not in ("text/html", "application/xhtml+xml"):
        return page, None
    tree = LexborHTMLParser(page.text)
    visible = LexborHTMLParser(page.text)  # clone() fails on some pages
    visible.strip_tags(["script", "style", "template"])
    text = " ".join(visible.body.text(separator=" ").split()) if visible.body else ""
    heading = tree.css_first("h1") or tree.css_first("title")
    label = " ".join(heading.text().split()) if heading else text
    short = len(text) < SHORT_PAGE_CHARS
    if short and BOT_CHECK.fullmatch(label):
        raise EngineError("blocked", "The site asks for a browser check before it answers.")
    if page.status != 200:
        return page, None
    if LOGIN_WALL.search(text) or short and (
        tree.css_first("input[type=password]") or LOGIN_PROMPT.search(text)
        or re.fullmatch(r"(?:sign in|log ?in|authentication) (?:required|to continue)", label, re.I)
        or re.fullmatch(r"(?:sign in|log ?in)", text, re.I)
    ):
        return replace(page, status=401), None
    missing = r"(?:error )?404(?:\b.*)?|(?:(?:this )?page |thread |article )?not found[.!]?"
    if short and re.fullmatch(missing, label, re.I):
        return replace(page, status=404), None
    shell = r"loading[. …]*|(?:please |you need to )?enable javascript.*|something went wrong[.!]?"
    if not text or short and re.fullmatch(shell, text, re.I):
        return replace(page, truncated=True), None
    return page, tree


PAGE_PARAM = re.compile(r"page|p|pg|paged|page_?(?:no|num|number)|start|offset|skip|cursor|after", re.I)
PAGE_PATH = re.compile(r"/(?:page[/-]?|p)?\d+/?$", re.I)


def _same_document(first: str, target: str) -> bool:
    """True for page 2 of a thread or list. False for a "next" link to another chapter."""
    a, b = urlsplit(first), urlsplit(target)

    def other_params(parts):
        return sorted(pair for pair in parse_qsl(parts.query) if not PAGE_PARAM.fullmatch(pair[0]))

    if _origin(first) != _origin(target) or other_params(a) != other_params(b):
        return False
    if a.path.rstrip("/") == b.path.rstrip("/"):
        return a.query != b.query
    return PAGE_PATH.sub("", b.path) in (a.path.rstrip("/"), re.sub(r"/page[/-]?1/?$", "", a.path))


def _starts_later(url):
    """True if the URL itself asks for page 2 or later."""
    return any(
        PAGE_PARAM.fullmatch(name) and value not in ("0", "1")
        for name, value in parse_qsl(urlsplit(url).query)
    )


def _next(tree, url, first_url, number):
    """The next page of the same document, which would be page `number`, or None."""
    links = tree.css('a[rel~=next][href], link[rel~=next][href]')
    current = tree.css_first('[aria-current=page], .pagination .active')
    named = rf"(?:go to )?page {number}(?: of \d+)?"
    for node in tree.css("a[href]"):
        label = " ".join((node.attributes.get("aria-label") or node.text()).split())
        if re.fullmatch(r"next(?: page)?[ »›→>]*", label, re.I):
            links.append(node)
        elif label.isdecimal() and len(label) < 8:
            if current and current.text().strip() == str(int(label) - 1):
                links.append(node)
        elif re.fullmatch(named, label, re.I) and not _starts_later(first_url):
            links.append(node)
    for link in links:
        try:
            target = check_url(urljoin(url, link.attributes["href"] or ""))
        except (EngineError, ValueError):
            continue
        if _same_document(first_url, target):
            return target


def _refresh(page):
    """Where a tiny page sends every reader with <meta http-equiv=refresh>, or None."""
    if page.content_type != "text/html" or len(page.raw) > MAX_REFRESH_BYTES:
        return None
    tree = LexborHTMLParser(page.text)
    tree.strip_tags(["noscript"])
    for node in tree.css("meta[http-equiv][content]"):
        if (node.attributes["http-equiv"] or "").lower() == "refresh":
            rule = r"\s*[0-5](?:\.\d*)?\s*[;,]\s*url\s*=\s*[\"']?([^\"']+)[\"']?\s*"
            if found := re.fullmatch(rule, node.attributes["content"] or "", re.I):
                target = check_url(urljoin(page.url, found.group(1).strip()))
                return target if target != page.url else None
    # A script that sends readers on, with the same address for those without scripts.
    without = re.search(r"<noscript>.*?http-equiv=[\"']?refresh[^>]*url=([^\"'>\s]+)", page.text, re.I | re.S)
    if without and page.text.count(without[1]) > 1 and "location" in page.text:
        target = check_url(urljoin(page.url, without[1]))
        return target if target != page.url else None
    return None


# --- fetch ---


class Fetcher:
    def __init__(
        self,
        *,
        renderer: Renderer | None = None,
        authenticator: Authenticator | None = None,
        timeout_s: float = 12.0,
        max_bytes: int = MAX_BYTES,
        cache_ttl_s: float = CACHE_TTL_S,
        test_allow: frozenset[tuple[str, int]] = frozenset(),
    ):
        """`test_allow` lists (host, port) pairs exempt from the address check.

        It exists for local test fixtures and is deliberately not readable from .env.
        """
        self._renderer = renderer
        self._authenticator = authenticator
        self._timeout_s = timeout_s
        self._max_bytes = max_bytes
        self._cache = _Cache(cache_ttl_s, CACHE_MAX_BYTES)
        self._test_allow = test_allow
        self._client = GuardedClient(test_allow, timeout_s)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def fetch(
        self, url: str, account: Account | None = None, seconds: float | None = None
    ) -> FetchedPage:
        """`seconds` is the time left. When it runs out, the pages that did arrive are returned."""
        url = check_url(url)
        if not account_applies(account, url, url):
            account = None
        key = self._cache.key(url, account)
        page = None if _fresh.get() else self._cache.get(key)
        if page is None:
            page = await self._fetch_http(url, account, seconds)
            if not _fresh.get() and page.status == 200 and not page.truncated:
                self._cache.put(key, page)
        return page

    async def _fetch_http(
        self, url: str, account: Account | None, seconds: float | None
    ) -> FetchedPage:
        seconds = self._timeout_s if seconds is None else min(self._timeout_s, seconds)
        deadline = time.monotonic() + seconds
        try:
            async with asyncio.timeout(seconds + 0.5):
                if account and account.login_url:
                    account = replace(account, login_url=check_url(urljoin(url, account.login_url)))
                cookie = account.cookie if account else ""
                jar = None
                auth = self._authenticator
                if account and not cookie and account.username and auth:
                    if account.login_url and hasattr(auth, "session_for"):
                        jar = await auth.session_for(account, self._test_allow)
                    else:
                        cookie = await auth.cookie_for(account)
                page = await self._pages(url, account, cookie, jar, deadline)
                renderer = self._renderer
                if renderer and renderer.wants(page):
                    if hasattr(renderer, "render_page"):
                        same = _origin(url) == _origin(page.url)
                        try:
                            async with asyncio.timeout(max(0.1, deadline - time.monotonic())):
                                page = await renderer.render_page(
                                    page, self._client, cookie if same else "",
                                    jar if same else None, self._max_bytes,
                                )
                        except TimeoutError:
                            page = replace(page, truncated=True)  # keep what plain HTTP gave
                    else:
                        page = await renderer.render(url, account)
                    page, _ = _inspect(page)
                if jar is not None and page.status == 401:
                    auth.forget(account, self._test_allow, jar)
                return page
        except BlockedAddress as exc:
            raise EngineError(
                "blocked", "Private and local network addresses are not allowed."
            ) from exc
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise EngineError("internal", "The page took too long to respond.") from exc
        except httpx.ConnectError as exc:
            raise EngineError("not_found", "Could not connect to the site.") from exc
        except (httpx.HTTPError, httpx.InvalidURL, UnicodeError) as exc:
            raise EngineError("internal", "The page could not be fetched.") from exc

    async def _get(self, url, account, cookie, jar, deadline, remaining):
        target = url
        answer_by = min(deadline, time.monotonic() + ANSWER_TIMEOUT_S)
        visitor = httpx.Cookies() if account is None else None  # some redirects need their cookie
        for _ in range(MAX_REDIRECTS + 1):
            allowed = account_applies(account, url, target)
            headers = {"Cookie": cookie} if allowed and cookie else {}
            async with (
                asyncio.timeout(max(0.1, answer_by - time.monotonic())) as waiting,
                self._client.stream(
                    "GET", target, headers=headers, cookies=jar if allowed else visitor
                ) as response,
            ):
                if response.has_redirect_location:
                    target = check_url(urljoin(target, response.headers["location"]))
                    continue
                waiting.reschedule(None)  # it answered; _read has its own limit
                page = await self._read(target, response, deadline, remaining)
            if page.status == 200 and (refresh := _refresh(page)):
                target = refresh
                continue
            return page
        raise EngineError("not_found", "The page redirects too many times.")

    async def _pages(self, url, account, cookie, jar, deadline):
        first = await self._get(url, account, cookie, jar, deadline, self._max_bytes)
        first, tree = _inspect(first)
        moved = _origin(url) != _origin(first.url)
        if not tree or first.truncated or account and moved:
            return first
        seen = {url, first.url}
        remaining = self._max_bytes - len(first.raw)
        current = first.url
        parts = []
        deadline = min(deadline, time.monotonic() + LATER_PAGES_S)
        try:
            while target := _next(tree, current, first.url, len(parts) + 2):
                if target in seen:
                    break
                if remaining <= 0 or len(parts) >= MAX_PAGES - 1:
                    first = replace(first, truncated=True)
                    break
                async with asyncio.timeout(max(0.1, deadline - time.monotonic())):
                    page = await self._get(target, account, cookie, jar, deadline, remaining)
                page, tree = _inspect(page)
                if page.url in seen:
                    break
                if not tree or page.truncated or _origin(page.url) != _origin(first.url):
                    first = replace(first, truncated=True, status=401 if page.status == 401 else 200)
                    break
                seen.update((target, page.url))
                current = page.url
                remaining -= len(page.raw)
                parts.append((tree.css_first("main") or tree.body).inner_html)
        except (EngineError, httpx.HTTPError, BlockedAddress, TimeoutError, ValueError):
            first = replace(first, truncated=True)  # keep the pages that did arrive
        if not parts:
            return first
        html = LexborHTMLParser(first.text)
        container = html.css_first("main") or html.body
        container.inner_html += "\n" + "\n".join(parts)
        return replace(first, text=html.html)

    async def _read(
        self, url: str, response: httpx.Response, deadline: float, remaining: int
    ) -> FetchedPage:
        if response.headers.get("x-amzn-waf-action"):  # sent with status 202
            raise EngineError("blocked", "The site asks for a browser check before it answers.")
        header = response.headers.get("content-type", "")
        content_type = header.split(";")[0].strip().lower()
        # PDFs come under many names, so any other type is judged by its first bytes.
        readable = (
            not content_type
            or content_type.startswith("text/")
            or content_type in TEXT_TYPES
            or content_type == PDF
            or content_type.endswith(("+json", "+xml"))
        )
        body = bytearray()
        truncated = False
        try:
            async with asyncio.timeout(max(0.1, deadline - time.monotonic())):
                async for chunk in response.aiter_bytes():
                    body += chunk
                    if not readable and len(body) >= 5 and not body.startswith(b"%PDF-"):
                        break
                    if len(body) > remaining:
                        del body[remaining:]
                        truncated = True
                        break
        except (TimeoutError, httpx.HTTPError):
            if not body:
                raise
            truncated = True  # return what arrived; the reply carries a "partial" warning
        raw = bytes(body)
        if raw.startswith(b"%PDF-"):
            content_type = PDF
        elif not readable:
            raise EngineError("unsupported", "This content type is not supported yet.")
        text = "" if content_type == PDF else decode(raw, header, truncated)
        if not content_type:
            content_type = "text/html" if "<" in text[:1000] else "text/plain"
        return FetchedPage(url, response.status_code, content_type, text, truncated, raw)
