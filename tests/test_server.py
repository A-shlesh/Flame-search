import logging
import time

import pytest

from engine.models import CONTRACT, KINDS, WARNING_CODES, EngineError, Hit
from tests.conftest import FakeProvider

FIND = {"query": "harbour ferry", "role": None, "freshness": None}


def check_warnings(warnings):
    for item in warnings:
        assert set(item) == {"code", "detail"} and item["code"] in WARNING_CODES
        assert len(item["detail"]) <= 300


def error(response):
    assert set(response.json()) == {"error"}
    assert set(response.json()["error"]) == {"code", "message"}
    return response.json()["error"]["code"]


def codes(response):
    check_warnings(response.json()["warnings"])
    return {w["code"] for w in response.json()["warnings"]}


def test_find_inspect_open(call, site):
    results = call("/find", **FIND).json()["results"]
    assert set(results[0]) == {"url", "title", "date", "trust", "why"}
    url = results[0]["url"]
    reply = call("/inspect", url=url, query="weekend departures").json()
    assert set(reply) == {"outline", "warnings"}
    top = reply["outline"][0]
    assert set(top) == {"slice_id", "kind", "title", "tokens"}
    assert len(reply["outline"]) == 2  # a short page is one section, table included, and a footer
    assert (top["kind"], top["title"]) == ("section", "Harbour ferry")
    opened = call("/open", url=url, slice_id=top["slice_id"]).json()
    assert set(opened) == {"slice_id", "kind", "content", "date", "warnings"}
    assert opened["slice_id"] == top["slice_id"] and opened["kind"] in KINDS
    assert opened["content"].startswith("Harbour ferry\n\nThe ferry crosses")
    assert "\nTimetable\nWeekend departures\nDay | First | Last\n" in opened["content"]
    assert "\nTimetable\nTimes are departures from the north pier.\n" in opened["content"]
    assert opened["date"] == "2026-03-04"
    assert codes(call("/open", url=url, slice_id=top["slice_id"])) == set()


def test_open_works_after_a_restart_and_ids_ignore_the_query(make_client, site):
    url = site.url + "/ferry.html"
    first = make_client()
    ids = {
        frozenset(s["slice_id"] for s in first("/inspect", url=url, query=q).json()["outline"])
        for q in ("fares", "weekend", "", "zzz")
    }
    assert len(ids) == 1
    for slice_id in ids.pop():
        assert make_client()("/open", url=url, slice_id=slice_id).json()["slice_id"] == slice_id


def test_site_search_uses_the_given_url_and_not_the_web(make_client, site):
    provider = FakeProvider()
    call = make_client(provider)
    source = {"search_url": site.url + "/results.html?q="}
    results = call("/find", **FIND, source=source).json()["results"]
    assert results[0]["url"] == site.url + "/ferry.html"
    assert results[0]["date"] == "2026-03-04"
    assert [r["url"] for r in results] == [site.url + "/ferry.html", site.url + "/gardening"]
    assert site.requests[0] == ("/results.html", "q=harbour+ferry", None)
    assert provider.calls == []
    source = {"search_url": site.url + "/results.json"}
    assert call("/find", **FIND, source=source).json()["results"][0]["date"] == "2026-01-05"


def test_account_never_reaches_the_web_provider(make_client, site):
    provider = FakeProvider()
    account = dict(username="u-1", password="p-1", login_url="", cookie="c=1")
    call = make_client(provider)
    call("/find", query="q", role="r", freshness={"max_age_days": 7}, account=account)
    assert sorted(provider.calls) == [("q", 20, 7), ("q r", 20, 7)]
    call("/find", **FIND, account=account, source={"search_url": site.url + "/results.html"})
    assert {cookie for _, _, cookie in site.requests} == {"c=1"}


@pytest.mark.parametrize(
    "path, fields",
    [
        ("/find", {}),
        ("/find", {**FIND, "query": 3}),
        ("/find", {**FIND, "freshness": {"max_age_days": 0}}),
        ("/find", {**FIND, "freshness": {"max_age_days": True}}),
        ("/find", {**FIND, "contract": "agent-search/2"}),
        ("/find", {**FIND, "source": {"search_url": "nope"}}),
        ("/inspect", {"url": "https://a.test"}),
        ("/inspect", {"url": "", "query": "x"}),
        ("/open", {"url": "not a url", "slice_id": "x"}),
        ("/open", {"url": "http://[bad/", "slice_id": "x"}),
    ],
)
def test_bad_requests(call, path, fields):
    assert error(call(path, **fields)) == "unsupported"


def test_bad_bodies_and_routes(call):
    for body in (b"", b"{", b"[]", b"\xff\xfe", b"[" * 100000, b"x" * 300_000):
        assert error(call.http.post("/find", content=body)) == "unsupported"
    assert error(call.http.get("/find")) == "unsupported"
    assert error(call.http.post("/other")) == "not_found"


def test_validation_errors_do_not_repeat_secrets(call):
    account = {"username": "u", "password": ["hunter2"], "login_url": "", "cookie": "hunter2\r\nX: 1"}
    response = call("/find", **FIND, account=account)
    assert error(response) == "unsupported" and "hunter2" not in response.text


def test_provider_failures_are_contract_errors(make_client, caplog):
    clean = make_client(FakeProvider(error=EngineError("internal", "No key.")))
    assert error(clean("/find", **FIND)) == "internal"
    crash = make_client(FakeProvider(error=RuntimeError("hunter2")))
    with caplog.at_level(logging.DEBUG):
        response = crash("/find", **FIND)
    assert error(response) == "internal"
    assert "hunter2" not in response.text + caplog.text
    assert make_client(FakeProvider())("/find", **FIND).json() == {"results": []}


@pytest.mark.parametrize(
    "path, expected",
    [
        ("/login.html", "login_required"),
        ("/status/401", "login_required"),
        ("/old.html", "outdated"),
        ("/shell.html", "partial"),
        ("/empty", "partial"),
        ("/status/404", "not_found"),
        ("/long", "partial"),  # more than 40 slices
        ("/deep", None),
        ("/broken.html", None),
        ("/plain", None),
    ],
)
def test_page_warnings(call, site, path, expected):
    found = codes(call("/inspect", url=site.url + path, query="x")) - {"other"}
    assert found == ({expected} - {None})


@pytest.mark.parametrize(
    "path, code",
    [
        ("/status/403", "blocked"),
        ("/status/429", "blocked"),
        ("/status/500", "internal"),
        ("/pdf", "unsupported"),
        ("/bad-gzip", "internal"),
        ("/to-private", "blocked"),
        ("/loop", "not_found"),
    ],
)
def test_bad_pages_give_errors_and_the_server_goes_on(call, site, path, code):
    assert error(call("/inspect", url=site.url + path, query="x")) == code
    assert error(call("/open", url=site.url + path, slice_id="x")) == code
    assert call("/inspect", url=site.url + "/ferry.html", query="x").status_code == 200


def test_unknown_slice(call, site):
    assert error(call("/open", url=site.url + "/ferry.html", slice_id="nope")) == "not_found"


def test_reply_sizes_and_counts(make_client, site):
    hits = [Hit(f"https://a.test/{i}/{'p' * 1900}", "ü" * 300, "é" * 900) for i in range(30)]
    call = make_client(FakeProvider(hits))
    found = call("/find", **FIND)
    assert len(found.content) <= 65536 and len(found.json()["results"]) == 10
    assert all(len(r["why"]) <= 300 for r in found.json()["results"])
    many = call("/inspect", url=site.url + "/many", query="x")
    assert len(many.content) <= 65536 and 0 < len(many.json()["outline"]) <= 45
    assert codes(many) == {"partial"}
    url = site.url + "/long"
    outline = call("/inspect", url=url, query="fox").json()["outline"]
    assert 10 < len(outline) <= 45
    assert all(1 <= len(s["slice_id"]) <= 200 for s in outline)
    for item in outline[::5]:
        opened = call("/open", url=url, slice_id=item["slice_id"])
        assert opened.status_code == 200 and len(opened.content) <= 262144


def test_a_long_page_lists_its_main_sections_and_says_what_is_missing(call, site):
    reply = call("/inspect", url=site.url + "/parts", query="lantern").json()
    titles = [s["title"] for s in reply["outline"]]
    assert titles[0] == "Lantern"
    assert {f"Part {i}" for i in range(6)} <= set(titles)
    total = 6 * 20 + 1  # each "Part intro." is joined to its first topic
    left_out = total - len(titles)
    assert reply["warnings"][-1]["code"] == "partial"
    assert reply["warnings"][-1]["detail"].startswith(f"{left_out} of {total} slices were left out.")


def test_time_budget(make_client, site):
    call = make_client(budget=0.4)
    started = time.monotonic()
    assert error(call("/inspect", url=site.url + "/slow", query="x")) == "internal"
    assert time.monotonic() - started < 1.2
    partial = make_client(timeout_s=0.4)("/inspect", url=site.url + "/drip", query="x")
    assert codes(partial) == {"partial"} and partial.json()["outline"]


def test_contract_name():
    assert CONTRACT == "agent-search/1"
