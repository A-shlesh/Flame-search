"""Recover embedded articles or render JavaScript through the guarded HTTP transport."""

import asyncio
import json
import logging
import re
import time
from collections import deque
from dataclasses import replace
from html import escape
from urllib.parse import urljoin

import httpx
from selectolax.lexbor import LexborHTMLParser

from .fetch import MAX_REDIRECTS, BlockedAddress, Fetcher, Renderer, _origin, check_url
from .login import make_authenticator
from .models import EngineError


# --- shell detection and embedded content ---

LOADING = re.compile(r"^(?:please wait|loading(?: content)?|initializing)[.…\s]*$", re.I)
JS_REQUIRED = re.compile(r"(?:enable|requires?|needs?) javascript|javascript is required", re.I)


def visible(html):
    tree = LexborHTMLParser(html)
    tree.strip_tags(["script", "style", "template", "noscript", "nav", "footer", "header"])
    return " ".join(tree.body.text(separator=" ").split()) if tree.body else ""


def menu_shell(html):
    tree = LexborHTMLParser(html)
    scripts = tree.css("script")
    writes = any(re.search(
        r"document\.write(?:ln)?\s*\(|\.(?:append(?:Child)?|insertAdjacentHTML|prepend|html)\s*\(|"
        r"\.(?:innerHTML|textContent)\s*=", node.text()
    ) for node in scripts)
    external = any(node.attributes.get("src") for node in scripts)
    root = tree.css_first("main, [role=main], #root, #app, #__next") is not None
    if not writes and not root:
        return False
    tree.strip_tags(["script", "style", "template", "noscript", "nav", "footer", "header"])
    if not tree.body:
        return True
    for node in reversed(tree.css(".header, .menu, .footer, .navbar, .pager, .pagination, [role=navigation]")):
        node.decompose()
    tree.strip_tags(["a", "button"])
    text = " ".join(tree.body.text(separator=" ").split())
    if text and not LOADING.fullmatch(text):
        return False
    return writes or bool(root and external)


def articles(data):
    if isinstance(data, list):
        for item in data:
            yield from articles(item)
    elif isinstance(data, dict):
        for key, value in data.items():
            if key in ("articleBody", "body", "content", "text") and isinstance(value, str):
                if value.strip() and not re.search(r"<[a-zA-Z!/]", value):
                    yield value
            elif key in ("@graph", "article", "post", "page", "mainEntity", "data", "items"):
                yield from articles(value)


def embedded(html):
    tree = LexborHTMLParser(html)
    for node in tree.css('script#__NEXT_DATA__, script[type="application/ld+json"]'):
        try:
            data = json.loads(node.text())
            if node.attributes.get("id") == "__NEXT_DATA__":
                data = data["props"]["pageProps"]
            body = "".join(f"<p>{escape(text)}</p>" for text in articles(data))
            if body:
                return f"<main>{body}</main>"
        except (ValueError, TypeError, KeyError, RecursionError):
            continue
    return ""


# --- guarded subrequests ---

log = logging.getLogger(__name__)

async def resource(client, url, cookie, jar, limit):
    origin = _origin(url)
    for _ in range(MAX_REDIRECTS + 1):
        headers = {"Cookie": cookie} if cookie else {}
        async with client.stream("GET", url, headers=headers, cookies=jar) as response:
            if response.has_redirect_location:
                url = check_url(urljoin(url, response.headers["location"]))
                if _origin(url) != origin:
                    return None
                continue
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if len(body) > limit:
                    return None
            return response.status_code, response.headers.get("content-type", "text/plain"), bytes(body)
    return None


def routing(source, client, cookie, jar, limit):
    remaining = limit
    initial = True

    async def handle(route):
        nonlocal remaining, initial
        request = route.request
        try:
            url = check_url(request.url)
            same = _origin(url) == _origin(source.url)
            if initial and request.is_navigation_request() and same:
                initial = False
                return await route.fulfill(content_type="text/html; charset=utf-8", body=source.text)
            allowed = {"script", "stylesheet", "xhr", "fetch"}
            if request.method != "GET" or request.resource_type not in allowed or remaining <= 0:
                return await route.abort()
            if not same and (cookie or jar is not None or request.resource_type != "script"):
                log.debug("Cross-origin %s refused", request.resource_type)
                return await route.abort()
            result = await resource(client, url, cookie, jar, remaining)
            if result:
                status, mime, body = result
                log.debug("%s HTTP %d (%d bytes)", request.resource_type, status, len(body))
                remaining -= len(body)
                if remaining >= 0:
                    return await route.fulfill(status=status, content_type=mime, body=body)
        except (EngineError, BlockedAddress, httpx.HTTPError, ValueError, TimeoutError) as exc:
            log.debug("%s failed: %s", request.resource_type, type(exc).__name__)
        await route.abort()

    return handle


# --- render readiness ---

class PageActivity:
    def __init__(self, url):
        self.origin = _origin(url)
        self.pending = set()
        self.changed = time.monotonic()

    def started(self, request):
        if request.resource_type in ("xhr", "fetch") and _origin(request.url) == self.origin:
            self.pending.add(request)
            self.changed = time.monotonic()

    def finished(self, request):
        if request in self.pending:
            self.pending.remove(request)
            self.changed = time.monotonic()

    async def settled(self, page, source, wants):
        previous = ""
        while True:
            text = await page.evaluate(r"""() => {
                const root = document.querySelector('#root, #app, #__next, main') || document.body;
                if (!root || root.getAttribute('aria-busy') === 'true') return '';
                return root.innerText.trim().replace(/\s+/g, ' ');
            }""")
            now = time.monotonic()
            if text != previous:
                log.debug("Rendered text length %d, pending data requests %d", len(text), len(self.pending))
                self.changed = now
                previous = text
            elif text and not self.pending and now - self.changed >= 0.25:
                html = await page.content()
                if not self.pending and self.changed <= now - 0.25 and not wants(replace(source, text=html)):
                    return html
            await asyncio.sleep(0.075)


# --- browser lifecycle ---

START_S = 10.0
RETRY_S = 60.0  # how long a page that could not be rendered is left alone

class Browser:
    def __init__(self):
        self.driver = self.browser = self.starting = None
        self.sites = deque(maxlen=128)
        self.failed = {}  # (page, had account) -> when rendering it failed

    def wants(self, page):
        if page.status != 200 or page.content_type not in ("text/html", "application/xhtml+xml"):
            return False
        if "<script" not in page.text.lower():
            return False
        text = visible(page.text)
        if not text or LOADING.fullmatch(text) or (len(text) < 250 and JS_REQUIRED.search(text)):
            return True
        if len(text) < 500 and menu_shell(page.text):
            return True
        if len(text) >= 80:
            return False
        root = LexborHTMLParser(page.text).css_first("#root, #app, #__next")
        if not root:
            return False
        label = root.text().strip()
        return not label or bool(LOADING.fullmatch(label)) or (
            _origin(page.url) in self.sites and root.attributes.get("aria-busy") == "true"
        )

    async def start(self):
        """The running browser. A page that gives up waiting doesn't stop it from starting for the next one."""
        if not self.browser or not self.browser.is_connected():
            if not self.starting or self.starting.done():
                self.starting = asyncio.create_task(self._launch())
            await asyncio.shield(self.starting)
        return self.browser

    async def _launch(self):
        from playwright.async_api import async_playwright

        if not self.driver:
            self.driver = await async_playwright().start()
        # Unhandled traffic fails closed. Only route.fulfill supplies network responses.
        self.browser = await self.driver.chromium.launch(
            proxy={"server": "http://127.0.0.1:1", "bypass": "<-loopback>"},
            args=["--disable-quic", "--force-webrtc-ip-handling-policy=disable_non_proxied_udp"],
        )

    async def render(self, url, account):
        fetcher = Fetcher(renderer=self, authenticator=make_authenticator())
        try:
            return await fetcher.fetch(url, account)
        finally:
            await fetcher.aclose()

    async def render_page(self, source, client, cookie, jar, limit):
        html = embedded(source.text)
        key = source.url, bool(cookie or jar)
        if not html:
            if time.monotonic() - self.failed.get(key, -RETRY_S) < RETRY_S:
                return replace(source, truncated=True)  # the next call would fail the same way
            try:
                from playwright.async_api import Error

                async with asyncio.timeout(START_S):
                    await self.start()  # the first time this can take seconds, which aren't the page's fault
                async with asyncio.timeout(4):
                    html = await self.run(source, client, cookie, jar, limit)
            except ImportError:
                return replace(source, truncated=True)
            except (Error, TimeoutError, OSError) as exc:
                log.debug("Render failed: %s", type(exc).__name__)
                if self.browser:  # else it is the browser that failed, not the page
                    if len(self.failed) >= 128:
                        self.failed.clear()
                    self.failed[key] = time.monotonic()
                return replace(source, truncated=True)
            if html and _origin(source.url) not in self.sites:
                self.sites.append(_origin(source.url))
        if not html or len(html.encode()) > limit:
            return replace(source, truncated=True)
        return replace(source, text=html, truncated=False)

    async def run(self, source, client, cookie, jar, limit):
        browser = await self.start()
        context = await browser.new_context(service_workers="block", accept_downloads=False)
        try:
            await context.route("**/*", routing(source, client, cookie, jar, limit))

            async def close_socket(ws):
                await ws.close()

            await context.route_web_socket("**/*", close_socket)
            page = await context.new_page()
            activity = PageActivity(source.url)
            page.on("request", activity.started)
            page.on("requestfinished", activity.finished)
            page.on("requestfailed", activity.finished)
            page.on("pageerror", lambda _: log.debug("Page script error"))
            # The outer four-second budget also covers slow script downloads.
            await page.goto(source.url, wait_until="domcontentloaded", timeout=4000)
            log.debug("DOM ready")
            if not self.wants(source):
                return await page.content()
            return await activity.settled(page, source, self.wants)
        finally:
            await context.close()

    async def aclose(self):
        if self.starting:
            await asyncio.gather(self.starting, return_exceptions=True)
        if self.browser:
            await self.browser.close()
        if self.driver:
            await self.driver.stop()
        self.browser = self.driver = None


def make_renderer() -> Renderer:
    return Browser()
