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
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import Protocol
from urllib.parse import urljoin, urlsplit

import httpcore
import httpx

from .models import Account, EngineError, FetchedPage

MAX_BYTES = 10_000_000
MAX_REDIRECTS = 8
CONNECT_TIMEOUT_S = 5.0
CACHE_TTL_S = 120.0
CACHE_MAX_BYTES = 64_000_000
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; AgentSearch/0.1)",
    "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,application/json;q=0.8,*/*;q=0.5",
    "Accept-Language": "en;q=0.9,*;q=0.5",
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
                found = await asyncio.get_running_loop().getaddrinfo(
                    host, port, type=socket.SOCK_STREAM
                )
        except TimeoutError as exc:
            raise httpcore.ConnectTimeout("DNS lookup timed out") from exc
        except (OSError, UnicodeError) as exc:
            raise httpcore.ConnectError("Host could not be resolved") from exc
        addresses = list(dict.fromkeys(item[4][0] for item in found))
        if (host, port) not in self._test_allow and not all(map(is_public, addresses)):
            raise BlockedAddress
        failure: Exception = httpcore.ConnectError("Host has no address")
        for address in addresses:
            try:
                return await self._inner.connect_tcp(
                    address, port, timeout, local_address, socket_options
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
        transport = httpx.AsyncHTTPTransport(trust_env=False)
        # httpx has no public way to set the network backend; httpx is pinned for this.
        transport._pool = httpcore.AsyncConnectionPool(
            ssl_context=httpx.create_ssl_context(trust_env=False),
            max_connections=50,
            max_keepalive_connections=20,
            keepalive_expiry=15.0,
            network_backend=GuardedBackend(test_allow),
        )
        self._client = httpx.AsyncClient(
            transport=transport,
            trust_env=False,
            follow_redirects=False,
            headers=HEADERS,
            timeout=httpx.Timeout(timeout_s, connect=CONNECT_TIMEOUT_S),
            # Never keep cookies: one request's session must not leak into another.
            cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=[])),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def fetch(self, url: str, account: Account | None = None) -> FetchedPage:
        url = check_url(url)
        if not account_applies(account, url, url):
            account = None
        key = self._cache.key(url, account)
        page = self._cache.get(key)
        if page is None:
            page = await self._fetch_http(url, account)
            if self._renderer and self._renderer.wants(page):
                page = await self._renderer.render(url, account)
            if page.status == 200 and not page.truncated:
                self._cache.put(key, page)
        return page

    async def _fetch_http(self, url: str, account: Account | None) -> FetchedPage:
        deadline = time.monotonic() + self._timeout_s
        try:
            async with asyncio.timeout(self._timeout_s + 0.5):
                cookie = account.cookie if account else ""
                if account and not cookie and account.username and self._authenticator:
                    cookie = await self._authenticator.cookie_for(account)
                target = url
                for _ in range(MAX_REDIRECTS + 1):
                    headers = {}
                    if cookie and account_applies(account, url, target):
                        headers["Cookie"] = cookie
                    async with self._client.stream("GET", target, headers=headers) as response:
                        location = response.headers.get("location")
                        if response.is_redirect and location:
                            target = check_url(urljoin(target, location))
                            continue
                        return await self._read(target, response, deadline)
                raise EngineError("not_found", "The page redirects too many times.")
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

    async def _read(self, url: str, response: httpx.Response, deadline: float) -> FetchedPage:
        header = response.headers.get("content-type", "")
        content_type = header.split(";")[0].strip().lower()
        if content_type and not (
            content_type.startswith("text/")
            or content_type in TEXT_TYPES
            or content_type == PDF
            or content_type.endswith(("+json", "+xml"))
        ):
            raise EngineError("unsupported", "This content type is not supported yet.")
        body = bytearray()
        truncated = False
        try:
            async with asyncio.timeout(max(0.1, deadline - time.monotonic())):
                async for chunk in response.aiter_bytes():
                    body += chunk
                    if len(body) > self._max_bytes:
                        del body[self._max_bytes :]
                        truncated = True
                        break
        except (TimeoutError, httpx.TimeoutException):
            if not body:
                raise
            truncated = True  # return what arrived; the reply carries a "partial" warning
        raw = bytes(body)
        text = "" if content_type == PDF else decode(raw, header, truncated)
        if not content_type:
            content_type = "text/html" if "<" in text[:1000] else "text/plain"
        return FetchedPage(url, response.status_code, content_type, text, truncated, raw)
