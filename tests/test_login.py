"""Local members-only forum, served by the existing loopback fixture."""

import re
from urllib.parse import parse_qs

import pytest

from conftest import Site
from engine.login import make_authenticator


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
        elif path == "/loop":
            handler.reply('<p>Once</p><a rel="next" href="/loop">More</a>')
        elif path == "/private":
            handler.reply('<p>First</p><a rel="next" href="/to-private">More</a>')
        elif path == "/to-private":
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
