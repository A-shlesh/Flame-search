"""Local browser checks. Run with -s to show the warm-browser comparison."""

import asyncio
import time
from statistics import median
from time import perf_counter

import pytest

from conftest import Site
from engine.browser import Browser, make_renderer
from engine.fetch import Fetcher
from engine.models import Account


# --- local pages ---

@pytest.fixture
def app(site, monkeypatch):
    original = Site.do_GET

    def get(handler):
        path = handler.path.split("?")[0]
        site.seen.append(path)
        if path == "/plain-page":
            handler.reply("<main>Open daily at 7.</main><script>void 0</script>")
        elif path == "/next-data":
            handler.reply('<div id="root"></div><script id="__NEXT_DATA__">'
                          '{"props":{"pageProps":{"article":{"body":"Morning & evening"}}}}'
                          '</script>')
        elif path == "/linked":
            handler.reply('<script type="application/ld+json">'
                          '{"articleBody":"Seats available."}</script>')
        elif path == "/catalog":
            handler.reply("""<div id="app"></div><script>
                const box = document.querySelector('#app');
                box.textContent = 'Library';
                fetch('/entries').then(r => r.text()).then(value => {
                    box.textContent = 'Results';
                    setTimeout(() => box.textContent += ' ' + value, 110);
                });
            </script>""")
        elif path == "/entries":
            time.sleep(0.45)
            handler.reply("New arrivals", content_type="text/plain")
        elif path == "/navigation":
            handler.reply("""<div class="header"><h1><a href="/">Home</a></h1></div>
                <div class="menu"><a href="/account">Members</a></div>
                <div id="entries"></div><script>
                const item = document.createElement('p');
                item.textContent = ['Library', 'hours'].join(' ');
                document.querySelector('#entries').appendChild(item);
                </script>""")
        elif path == "/static":
            handler.reply('<nav>Home</nav><p>Yes.</p><script>document.title = "Home"</script>')
        elif path == "/app":
            handler.reply('<header>Forum</header><main id="root">Loading...</main><img src="/photo">'
                          '<script src="/client.js"></script>')
        elif path == "/client.js":
            handler.reply("""
                async function load() {
                    const result = await fetch('/data');
                    const value = await result.text();
                    const old = localStorage.getItem('previous') || 'fresh';
                    localStorage.setItem('previous', value);
                    document.querySelector('main').textContent = old + ' ' + value;
                }
                setTimeout(load, 150);
            """, content_type="application/javascript")
        elif path == "/data":
            handler.reply(handler.headers.get("Cookie", "guest"), content_type="text/plain")
        elif path == "/blocked-app":
            handler.reply("""<main>Loading...</main><script>
                fetch('/to-local').catch(() => document.querySelector('main').textContent =
                    'Redirect ' + 'refused');
                </script>""")
        else:
            original(handler)

    site.seen = []
    monkeypatch.setattr(Site, "do_GET", get)
    return site


def client(app, renderer):
    return Fetcher(renderer=renderer, test_allow=frozenset({("127.0.0.1", app.port)}),
                   cache_ttl_s=0)


# --- fallback selection ---

def test_http_and_embedded_pages_never_launch(app):
    async def run():
        renderer = make_renderer()
        fetcher = client(app, renderer)
        try:
            for path, text in [("/plain-page", "Open daily"), ("/next-data", "Morning &amp; evening"),
                               ("/linked", "Seats available.")]:
                page = await fetcher.fetch(app.url + path)
                assert text in page.text and not page.truncated
            assert (await fetcher.fetch(app.url + "/pdf")).raw.startswith(b"%PDF")
            assert renderer.driver is None
        finally:
            await fetcher.aclose()
            await renderer.aclose()

    asyncio.run(run())


def test_browser_timeout_keeps_partial_shell(app, monkeypatch):
    async def timeout(*args):
        raise TimeoutError

    async def run():
        renderer = Browser()
        monkeypatch.setattr(renderer, "run", timeout)
        fetcher = client(app, renderer)
        try:
            page = await fetcher.fetch(app.url + "/app")
            assert page.truncated and "Loading..." in page.text
            monkeypatch.setattr(renderer, "run", None)  # a second try would now fail loudly
            again = await fetcher.fetch(app.url + "/app")
            assert again.truncated and "Loading..." in again.text
        finally:
            await fetcher.aclose()

    asyncio.run(run())


def test_browser_contexts_and_redirects(app):
    async def run():
        renderer = Browser()
        fetcher = client(app, renderer)
        try:
            # Surface launch errors directly instead of reporting a missing reply.
            await renderer.start()
            for user in ("one", "two"):
                page = await fetcher.fetch(app.url + "/app", Account(cookie=f"id={user}"))
                assert f"fresh id={user}" in page.text and not page.truncated
            assert "/photo" not in app.seen and app.seen.count("/app") == 2
            assert len(renderer.sites) == 1
            browser = renderer.browser
            page = await fetcher.fetch(app.url + "/blocked-app")
            assert "Redirect refused" in page.text and not page.truncated
            assert "/to-local" in app.seen and "/ferry.html" not in app.seen
            assert renderer.browser is browser and not browser.contexts
        finally:
            await fetcher.aclose()
            await renderer.aclose()

    asyncio.run(run())


def test_menu_and_delayed_catalog(app):
    async def run():
        renderer = Browser()
        fetcher = client(app, renderer)
        try:
            static = await fetcher.fetch(app.url + "/static")
            assert "Yes." in static.text and renderer.driver is None
            for path, expected in [("/catalog", "Results New arrivals"), ("/navigation", "Library hours")]:
                page = await fetcher.fetch(app.url + path)
                assert expected in page.text and not page.truncated
            assert app.seen.count("/entries") == 1
        finally:
            await fetcher.aclose()
            await renderer.aclose()

    asyncio.run(run())


# --- timing ---

def test_http_speed(app):
    async def run():
        renderer = Browser()
        fetcher = client(app, renderer)
        url = app.url + "/plain-page"
        try:
            await renderer.start()
            direct, rendered = [], []
            for _ in range(7):
                start = perf_counter()
                page = await fetcher.fetch(url)
                direct.append(perf_counter() - start)
                start = perf_counter()
                source = await fetcher.fetch(url)
                html = await renderer.run(source, fetcher._client, "", None, 100_000)
                rendered.append(perf_counter() - start)
                assert "Open daily at 7." in html and "Open daily at 7." in page.text
            ratio = median(rendered) / median(direct)
            print(f"Median HTTP {median(direct):.4f}s, warm browser {median(rendered):.4f}s, "
                  f"speedup {ratio:.1f}x")
            assert ratio >= 3
        finally:
            await fetcher.aclose()
            await renderer.aclose()

    asyncio.run(run())


def test_a_slow_browser_start_is_not_blamed_on_the_page(monkeypatch):
    from engine.models import FetchedPage

    page = FetchedPage("https://fern.test/", 200, "text/html", '<div id="root"></div><script src="/app.js"></script>')
    renderer = Browser()
    started = []

    class Running:
        def is_connected(self):
            return True

        async def close(self):
            pass

    async def launch():
        started.append(1)
        await asyncio.sleep(0.3)
        renderer.browser = Running()

    async def run(*_):
        return "<main>Open daily at 7.</main>"

    async def both():
        monkeypatch.setattr(renderer, "_launch", launch)
        monkeypatch.setattr(renderer, "run", run)
        monkeypatch.setattr("engine.browser.START_S", 0.05)
        first = await renderer.render_page(page, None, "", None, 10_000)
        monkeypatch.setattr("engine.browser.START_S", 5)
        second = await renderer.render_page(page, None, "", None, 10_000)
        await renderer.aclose()
        return first, second

    first, second = asyncio.run(both())
    assert first.truncated and "Open daily" in second.text and len(started) == 1
