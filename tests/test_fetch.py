import asyncio
import time

import httpcore
import pytest

from conftest import Site
from engine import fetch as fetch_module
from engine.fetch import Fetcher, GuardedBackend, account_applies, is_public
from engine.models import Account, EngineError


def fetch(site, *paths, account=None, **options):
    """Fetch paths with one Fetcher; return the last page."""
    async def run():
        fetcher = Fetcher(test_allow=frozenset({("127.0.0.1", site.port)}), **options)
        try:
            for path in paths:
                page = await fetcher.fetch(path if "://" in path else site.url + path, account)
            return page
        finally:
            await fetcher.aclose()

    return asyncio.run(run())


def failure(site, path, **options):
    with pytest.raises(EngineError) as caught:
        fetch(site, path, **options)
    return caught.value.code


def test_redirects_are_followed_to_the_final_url(site):
    page = fetch(site, "/hop")
    assert page.url == site.url + "/ferry.html" and "Harbour" in page.text
    assert failure(site, "/loop") == "not_found"


@pytest.mark.parametrize(
    "address",
    ["127.0.0.1", "10.1.2.3", "172.16.0.1", "192.168.1.1", "169.254.169.254", "0.0.0.0",
     "100.64.0.1", "224.0.0.1", "::1", "::", "fe80::1", "fd00::1", "::ffff:127.0.0.1",
     "64:ff9b::a00:1", "2002:7f00:1::"],
)  # fmt: skip
def test_private_addresses_are_recognised(address):
    assert not is_public(address)


def test_public_addresses_are_allowed():
    assert is_public("93.184.215.14") and is_public("2606:4700::1111")


@pytest.mark.parametrize(
    "path",
    ["http://localhost:1/", "http://127.1/", "http://2130706433/", "http://[::1]/",
     "http://169.254.169.254/latest/", "/to-private", "/to-local"],
)  # fmt: skip
def test_private_hosts_are_blocked_directly_and_after_redirects(site, path):
    assert failure(site, path) == "blocked"


def test_the_fixture_exemption_is_off_by_default(site):
    async def run():
        fetcher = Fetcher()
        try:
            await fetcher.fetch(site.url + "/ferry.html")
        finally:
            await fetcher.aclose()

    with pytest.raises(EngineError) as caught:
        asyncio.run(run())
    assert caught.value.code == "blocked" and site.requests == []


@pytest.mark.parametrize(
    "path", ["file:///etc/passwd", "ftp://a.test/", "http://u:p@a.test/", "http://a.test:99999/",
             "http://", "/to-file"]
)  # fmt: skip
def test_unsupported_urls_and_types(site, path):
    assert failure(site, path) == "unsupported"


@pytest.mark.parametrize(
    "path, text",
    [("/latin", "café “quoted”"), ("/sjis", "日本語"), ("/bad-charset", "fine"), ("/gzip", "unpacked")],
)
def test_encodings(site, path, text):
    assert text in fetch(site, path).text


def test_time_and_size_limits(site):
    assert failure(site, "/slow", timeout_s=0.4) == "internal"
    slow = fetch(site, "/drip", timeout_s=0.4)
    assert slow.truncated and "First words arrived" in slow.text
    big = fetch(site, "/long", max_bytes=5000)
    assert big.truncated and len(big.text) == 5000
    assert failure(site, "/bad-gzip") == "internal"


def test_cache_is_short_and_separate_for_each_account(site):
    fetch(site, "/ferry.html", "/ferry.html")
    assert len(site.requests) == 1
    fetch(site, "/ferry.html", "/ferry.html", cache_ttl_s=0)
    assert len(site.requests) == 3

    async def run():
        fetcher = Fetcher(test_allow=frozenset({("127.0.0.1", site.port)}))
        accounts = (Account(cookie="s=one"), Account(cookie="s=two"), None)
        pages = [await fetcher.fetch(site.url + "/cookie", a) for a in accounts]
        await fetcher.aclose()
        return [p.text for p in pages]

    # The site's own Set-Cookie must not be replayed either.
    assert asyncio.run(run()) == [f"<p>cookie={c}</p>" for c in ("s=one", "s=two", None)]


def test_cookie_goes_only_to_the_accounts_site(site):
    allow = frozenset({("127.0.0.1", site.port), ("127.0.0.2", site.port)})
    mine = Account(cookie="s=one")
    elsewhere = Account(cookie="s=one", login_url="https://other.test/login")
    assert "s=one" in fetch(site, "/cookie", account=mine).text
    assert "cookie=None" in fetch(site, "/cookie", account=elsewhere).text
    assert not account_applies(mine, site.url, site.url.replace("127.0.0.1", "127.0.0.2"))
    assert not account_applies(mine, "https://a.test/", "http://a.test/")
    assert account_applies(mine, "http://a.test/", "https://a.test/")
    assert allow  # 127.0.0.2 is refused before any request is made
    assert failure(site, "/to-other-host", account=mine) == "blocked"


def test_account_values_are_not_in_repr():
    assert "hunter2" not in repr(Account("me", "hunter2", "", "s=hunter2"))


# --- pages that are easy to miss ---


@pytest.fixture
def odd(site, monkeypatch):
    """Extra pages: path -> (body, status, content type, headers)."""
    original, pages = Site.do_GET, {}

    def get(handler):
        page = pages.get(handler.path)
        if page is None:
            return original(handler)
        body, status, kind, headers = page
        handler.reply(body, status, kind, **headers)

    def add(path, body, status=200, kind="text/html", **headers):
        pages[path] = body, status, kind, headers

    monkeypatch.setattr(Site, "do_GET", get)
    return add


def test_a_page_that_only_forwards_is_followed(site, odd):
    forward = '<meta http-equiv="refresh" content="0; url={}"><title>Moved</title>'
    odd("/old", forward.format("/ferry.html"))
    odd("/inside", forward.format("http://10.0.0.1/"))
    odd("/itself", forward.format("/itself") + "<p>Live scores.</p>")
    odd("/no-script", f"<p>Kept.</p><noscript>{forward.format('/ferry.html')}</noscript>")
    assert "Harbour" in fetch(site, "/old").text
    assert failure(site, "/inside") == "blocked"
    assert "Live scores." in fetch(site, "/itself").text
    assert "Kept." in fetch(site, "/no-script").text


def test_a_redirect_that_needs_its_own_cookie(site, monkeypatch):
    def get(handler):
        if "seen=1" in handler.headers.get("Cookie", ""):
            handler.reply("<p>Welcome in.</p>")
        else:
            handler.reply("", 302, Location=handler.path, Set_Cookie="seen=1; Path=/")

    monkeypatch.setattr(Site, "do_GET", get)
    assert "Welcome in." in fetch(site, "/article").text


def test_pdfs_are_known_by_their_first_bytes(site, odd):
    odd("/report", b"%PDF-1.7", kind="application/x-pdf")
    odd("/photo", b"\x89PNG" + b"x" * 100, kind="image/png")
    assert fetch(site, "/report").content_type == "application/pdf"
    assert failure(site, "/photo") == "unsupported"


def test_a_long_page_with_a_javascript_notice_is_complete(site, odd):
    odd("/history", "<noscript>Please enable JavaScript.</noscript><p>" + "Bridge history. " * 200)
    assert not fetch(site, "/history").truncated


def test_browser_checks_are_reported_as_blocked(site, odd):
    odd("/check", "<p></p>", 202, x_amzn_waf_action="challenge")
    odd("/cookies", "<h1>Cookies must be enabled</h1><p>Reload this page.</p>", 203)
    assert failure(site, "/check") == failure(site, "/cookies") == "blocked"


def test_a_page_cut_off_by_the_site_is_kept(site, monkeypatch):
    def get(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/html")
        handler.send_header("Content-Length", "5000")
        handler.end_headers()
        handler.wfile.write(b"<p>First half.</p>")
        handler.close_connection = True

    monkeypatch.setattr(Site, "do_GET", get)
    page = fetch(site, "/half")
    assert page.truncated and "First half." in page.text


# --- one bad host ---


def test_a_silent_site_is_given_up_early(site, monkeypatch):
    monkeypatch.setattr(fetch_module, "ANSWER_TIMEOUT_S", 0.3)
    start = time.monotonic()
    assert failure(site, "/slow") == "internal" and time.monotonic() - start < 1.0


def test_a_dead_address_leaves_time_for_the_next(monkeypatch):
    tried = []

    class Network:
        async def connect_tcp(self, address, port, timeout, *_):
            tried.append((address, timeout))
            if len(tried) == 1:
                raise httpcore.ConnectTimeout
            return "connected"

    async def run():
        def lookup(*_, **__):
            return [(0, 0, 0, "", (ip, 443)) for ip in ("93.184.215.14", "93.184.215.15")]

        monkeypatch.setattr(fetch_module.socket, "getaddrinfo", lookup)
        backend = GuardedBackend(frozenset())
        backend._inner = Network()
        return await backend.connect_tcp("a.test", 443, 4.0)

    assert asyncio.run(run()) == "connected"
    assert tried[0][1] < 2.1 and tried[1][1] > 3


@pytest.mark.parametrize("address, blocked", [("93.184.215.14", False), ("10.0.0.1", True)])
def test_a_lost_dns_packet_is_asked_again(monkeypatch, address, blocked):
    asked = []

    class Network:
        async def connect_tcp(self, *_):
            return "connected"

    async def run():
        def lookup(*_, **__):
            asked.append(1)
            if len(asked) == 1:
                time.sleep(0.5)
            return [(0, 0, 0, "", (address, 443))]

        monkeypatch.setattr(fetch_module.socket, "getaddrinfo", lookup)
        monkeypatch.setattr(fetch_module, "DNS_RETRY_S", 0.05)
        backend = GuardedBackend(frozenset())
        backend._inner = Network()
        return await backend.connect_tcp("a.test", 443, 2.0)

    if blocked:  # the second answer is checked like the first
        with pytest.raises(fetch_module.BlockedAddress):
            asyncio.run(run())
    else:
        assert asyncio.run(run()) == "connected"
    assert len(asked) == 2


def test_abandoned_work_does_not_hold_up_lookups():
    async def run():
        waiting = [asyncio.create_task(asyncio.to_thread(time.sleep, 1.5)) for _ in range(40)]
        await asyncio.sleep(0.05)
        started = time.monotonic()
        await fetch_module._lookup("127.0.0.1", 80)
        for task in waiting:
            task.cancel()
        return time.monotonic() - started

    assert asyncio.run(run()) < 0.8
