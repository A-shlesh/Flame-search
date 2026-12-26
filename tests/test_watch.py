"""Live changes on a local page, including checks inside the HTTP cache lifetime."""

import pytest

from conftest import Site
from engine import watch


# --- local page ---


@pytest.fixture
def notice(site, monkeypatch):
    site.body = "<h2>Hours</h2><p>Doors open at 9.</p><h2>Parking</h2><p>Free parking.</p>"
    site.hits = 0

    def get(handler):
        site.hits += 1
        handler.reply(site.body)

    monkeypatch.setattr(Site, "do_GET", get)
    return site


def save(call, notice):
    response = call.http.post("/watch", json={"url": notice.url})
    assert response.status_code == 200, response.text
    return "/watch/" + response.json()["watch_id"] + "/check"


# --- comparisons ---


def test_recheck_uses_fresh_page_and_keeps_original(call, notice):
    path = save(call, notice)
    assert call.http.post(path).json()["changes"] == []
    notice.body = notice.body.replace("at 9.", "at 10.")
    changes = call.http.post(path).json()["changes"]
    assert len(changes) == 1
    change = changes[0]
    assert change["change"] == "changed" and change["slice_id"]
    assert change["before"].endswith("Doors open at 9.")
    assert change["after"].endswith("Doors open at 10.")
    assert call.http.post(path).json()["changes"] == changes
    assert notice.hits == 4


def test_added_and_removed_sections(call, notice):
    path = save(call, notice)
    notice.body = "<h2>Hours</h2><p>Doors open at 9.</p><h2>Entry</h2><p>Bring ID.</p>"
    diff = call.http.post(path).json()["changes"]
    removed, added = diff
    assert removed["change"] == "removed" and removed["after"] is None
    assert removed["before"].endswith("Free parking.")
    assert added["change"] == "added" and added["before"] is None
    assert added["after"].endswith("Bring ID.")


@pytest.mark.parametrize("body", ["<h1>Sign in required</h1>", "<div></div>"])
def test_failed_check_preserves_snapshot(call, notice, body):
    path = save(call, notice)
    original = notice.body
    notice.body = body
    assert call.http.post(path).status_code == 403
    notice.body = original
    assert call.http.post(path).json()["changes"] == []


def test_expired_watch_does_not_fetch(call, notice, monkeypatch):
    monkeypatch.setattr(watch, "TTL", 0)
    path = save(call, notice)
    assert call.http.post(path).status_code == 404
    assert notice.hits == 1


def test_watch_uses_existing_address_guard(call):
    response = call.http.post("/watch", json={"url": "http://127.0.0.1:1/"})
    assert response.status_code == 403
