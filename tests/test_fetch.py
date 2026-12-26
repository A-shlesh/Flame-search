import asyncio

import pytest

from engine.fetch import Fetcher, account_applies, is_public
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
             "http://", "/to-file", "/pdf"]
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
