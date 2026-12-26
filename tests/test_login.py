"""Local members-only forum, served by the existing loopback fixture."""

import asyncio
import re
import time
from urllib.parse import parse_qs

import pytest

from conftest import FakeProvider, Site
from engine import login, server
from engine.fetch import Fetcher, _same_document
from engine.login import make_authenticator
from engine.models import EngineError, Hit


@pytest.fixture
def forum(site, make_client, monkeypatch):
    site.posts = 0

    def get(handler):
        path = handler.path
        cookie = handler.headers.get("Cookie", "")
        if path.startswith("/login"):
            action = "//localhost:1/post" if "foreign" in path else "/post"
            handler.reply(
                f'<form method="POST" action="{action}">'
                '<input type="hidden" name="csrf" value="a&amp;b">'
                '<input type="hidden" name="return" value="/thread">'
                '<input type="email" name="member"><input type="password" name="pin">'
                '</form>', Set_Cookie="challenge=abc; Path=/post"
            )
        elif path == "/missing":
            handler.reply("<h1>Page not found</h1>")
        elif path == "/shell":
            handler.reply('<div id="root">Loading…</div><script>start()</script>')
        elif path == "/slow":
            handler.reply('<p>First part</p><a rel="next" href="?page=2">More</a>')
        elif path == "/slow?page=2":
            time.sleep(1.5)
            handler.reply("<p>Late part</p>")
        elif path == "/loop":
            handler.reply('<p>Once</p><a rel="next" href="/loop">More</a>')
        elif path == "/t/88":
            handler.reply("<main><p>Page 1 of 2.</p><p>Early reply.</p></main>"
                          '<aside><a href="/t/89?page=2">Page 2</a> <a href="/t/88?page=2">Page 2</a></aside>')
        elif path == "/t/88?page=2":
            handler.reply("<main><p>Page 2 of 2.</p><p>Late reply.</p></main>"
                          '<a href="/t/88">Page 1</a> <a href="/t/88?page=3">Page 3</a>')
        elif path == "/t/88?page=3":
            handler.reply("<main><p>Last reply.</p></main>")
        elif path.startswith("/guide/"):
            handler.reply(f"<main><h1>Guide {path}</h1><p>One chapter.</p></main>"
                          '<link rel="next" href="/guide/streams.html"><a href="/guide/streams.html">Next</a>'
                          '<a href="/guide/ch02.html">Page 2</a> <a href="#page-2">Page 2</a>')
        elif path == "/private":
            handler.reply('<p>First</p><a rel="next" href="?page=2">More</a>')
        elif path == "/private?page=2":
            handler.reply("", 302, Location="http://127.0.0.1:1/")
        elif not cookie.startswith("session="):
            handler.reply("<h1>Sign in required</h1>")
        else:
            user = cookie.split("=")[1]
            number = int(parse_qs(path.partition("?")[2]).get("page", ["1"])[0])
            start = 1 + (number - 1) * 5
            replies = "".join(
                f"<p>{user} reply {i}.</p>" for i in range(start, min(15, start + 5))
            )
            links = {
                1: '<a rel="next" href="?page=2">Forward</a>',
                2: '<a href="?page=3">Next »</a>',
            }
            handler.reply(f"<main>{replies}<nav>{links.get(number, '')}</nav></main>")

    def post(handler):
        site.posts += 1
        fields = parse_qs(handler.rfile.read(int(handler.headers["Content-Length"])).decode())
        user = fields.pop("member", [""])[0]
        if (handler.path != "/post" or handler.headers.get("Cookie") != "challenge=abc"
                or fields != {"csrf": ["a&b"], "return": ["/thread"], "pin": ["valid"]}):
            handler.reply("", 403)
            return
        handler.reply("", 303, Set_Cookie=f"session={user}; HttpOnly; Path=/", Location="/thread")

    monkeypatch.setattr(Site, "do_GET", get)
    monkeypatch.setattr(Site, "do_POST", post, raising=False)
    return make_client(authenticator=make_authenticator())


def account(user, password="valid"):
    return dict(username=user, password=password, login_url="/login", cookie="")


def test_forum_sessions_and_all_replies(forum, site, caplog):
    caplog.set_level("INFO")
    url = site.url + "/thread"
    for user in ("fern", "oak"):
        fields = dict(url=url, account=account(user))
        result = forum("/inspect", query="reply", **fields).json()
        assert all(w["code"] == "other" for w in result["warnings"])
        content = " ".join(
            forum("/open", slice_id=row["slice_id"], **fields).json()["content"]
            for row in result["outline"]
        )
        assert re.findall(r"(\w+) reply (\d+)\.", content) == [
            (user, str(i)) for i in range(1, 15)
        ]
        forum("/inspect", url=url + "?again", query="", account=account(user))
    assert site.posts == 2
    for credentials in (None, account("fern", "wrong")):
        result = forum("/inspect", url=url, query="", account=credentials).json()
        assert "login_required" in {w["code"] for w in result["warnings"]}
    assert not any(s in caplog.text for s in ("fern", "oak", "challenge=", "/login", "session="))


@pytest.mark.parametrize("path, code", [
    ("/missing", "not_found"), ("/shell", "partial"), ("/private", "partial"),
])
def test_page_state(forum, site, path, code):
    result = forum("/inspect", url=site.url + path, query="x").json()
    assert code in {w["code"] for w in result["warnings"]}


def test_cycle_stops(forum, site):
    result = forum("/inspect", url=site.url + "/loop", query="x").json()
    assert len(result["outline"]) == 1 and not result["warnings"]


def test_cross_origin_form_is_refused(forum, site):
    credentials = account("fern") | {"login_url": "/login?foreign"}
    result = forum("/inspect", url=site.url + "/thread", query="x", account=credentials).json()
    assert result["error"]["code"] == "blocked"
    assert site.posts == 0


@pytest.mark.parametrize("first, target, same", [
    ("https://a.test/thread?id=7", "https://a.test/thread?id=7&page=2", True),
    ("https://a.test/thread/7", "https://a.test/thread/7/page/2", True),
    ("https://a.test/thread/7/", "https://a.test/thread/7/page-2", True),
    ("https://a.test/list/page/1", "https://a.test/list/page/2", True),
    ("https://a.test/book/ch04-01.html", "https://a.test/book/ch04-02.html", False),
    ("https://a.test/docs/tasks.html", "https://a.test/docs/streams.html", False),
    ("https://a.test/article?id=7", "https://a.test/article?id=8", False),
    ("https://a.test/t/4", "https://a.test/t/4?page=2", True),
    ("https://a.test/t/4", "https://a.test/t/5?page=2", False),
    ("https://a.test/docs/current/tutorial-sql.html",
     "https://a.test/docs/current/tutorial-sql-intro.html", False),
    ("https://a.test/3/tutorial/controlflow.html",
     "https://a.test/3/tutorial/datastructures.html", False),
    ("https://a.test/thread/7", "https://a.test/thread/8", False),
    ("https://a.test/thread", "https://b.test/thread?page=2", False),
])
def test_only_pages_of_the_same_document_are_joined(first, target, same):
    assert _same_document(first, target) is same


def read(site, path, **options):
    async def run():
        fetcher = Fetcher(test_allow=frozenset({("127.0.0.1", site.port)}), **options)
        try:
            return await fetcher.fetch(site.url + path)
        finally:
            await fetcher.aclose()

    return asyncio.run(run())


def test_plain_page_links_join_only_the_same_thread(site, forum):
    text = read(site, "/t/88").text
    assert text.index("Early reply") < text.index("Late reply") < text.index("Last reply")
    later = read(site, "/t/88?page=2").text
    assert "Late reply" in later and "Early reply" not in later and "Last reply" not in later


@pytest.mark.parametrize("path", ["/guide/tasks.html", "/guide/ch01.html"])
def test_a_documentation_chapter_stays_one_page(site, forum, path):
    page = read(site, path)
    assert page.text.count("One chapter.") == 1 and not page.truncated


def test_a_login_that_hangs_is_given_up(site, forum, monkeypatch):
    monkeypatch.setattr(login, "LOGIN_TIMEOUT_S", 0.3)
    start = time.monotonic()
    credentials = account("fern") | {"login_url": "/slow?page=2"}  # answers after 1.5 seconds
    result = forum("/inspect", url=site.url + "/thread", query="x", account=credentials).json()
    assert result["error"]["code"] == "internal" and time.monotonic() - start < 1.2


def test_slow_later_page_keeps_the_first(site, make_client, forum):
    client = make_client(timeout_s=0.8)
    result = client("/inspect", url=site.url + "/slow", query="first").json()
    assert result["outline"] and "partial" in {w["code"] for w in result["warnings"]}


def test_time_left_limits_later_pages(site, forum):
    async def run():
        fetcher = Fetcher(test_allow=frozenset({("127.0.0.1", site.port)}))
        try:
            start = time.monotonic()
            page = await fetcher.fetch(site.url + "/slow", seconds=0.5)
            return page, time.monotonic() - start
        finally:
            await fetcher.aclose()

    page, took = asyncio.run(run())
    assert "First part" in page.text and page.truncated and took < 1.2


def test_find_keeps_a_thread_whose_later_page_is_slow(site, make_client, forum, monkeypatch):
    opened = []

    async def keep(found, context):
        opened.extend(found)
        return server.rank.rank_hits([item.hit for item in found], context)

    monkeypatch.setattr(server.rank, "rank_candidates", keep)
    monkeypatch.setattr(server, "OPEN_EACH_S", 1.0)  # page 2 takes 1.5 seconds
    client = make_client(FakeProvider([Hit(site.url + "/slow", "Thread", "", None)]))
    client("/find", query="first part", role=None, freshness=None)
    assert not opened[0].problem and "First part" in opened[0].doc.slices[0].text
    assert [w.code for w in opened[0].warnings] == ["partial"]


@pytest.mark.parametrize("body, kind", [(b"%PDF-1.7", "application/pdf"), (b"\x00\x01", None)])
def test_a_download_is_accepted_only_if_it_is_a_pdf(site, monkeypatch, body, kind):
    reply = lambda handler: handler.reply(body, content_type="application/octet-stream")  # noqa: E731
    monkeypatch.setattr(Site, "do_GET", reply)
    fetcher = Fetcher(test_allow=frozenset({("127.0.0.1", site.port)}))
    if kind:
        assert asyncio.run(fetcher.fetch(site.url + "/file")).content_type == kind
    else:
        with pytest.raises(EngineError, match="not supported"):
            asyncio.run(fetcher.fetch(site.url + "/file"))
