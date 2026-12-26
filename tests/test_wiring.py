"""Phase 0: the names and behaviour every owner's branch relies on."""

import asyncio
import inspect
import sys
import time
import types

import pytest
from fastapi import APIRouter, Request

import engine
from engine import ai, rank, safety, server
from engine.config import Settings
from engine.fetch import Fetcher
from engine.models import Candidate, EngineError, FetchedPage, Hit, QueryContext, Warning
from tests.conftest import FakeProvider

FIND = {"query": "ferry", "role": None, "freshness": None}


def test_stand_ins_match_the_plan():
    assert str(inspect.signature(ai.ask_json)) == (
        "(task: 'str', prompt: 'str', schema: 'dict', timeout_s: 'float' = 5.0) -> 'dict | None'"
    )
    assert asyncio.run(ai.ask_json("t", "p", {})) is None
    hit = Hit("https://a.test/", "Ferry")
    assert Candidate(hit, None) == Candidate(hit, None, (), "", False)
    ranked = asyncio.run(rank.rank_candidates([Candidate(hit, None)], QueryContext("ferry")))
    assert [item.hit for item in ranked] == [hit]
    assert FetchedPage("u", 200, "text/html", "").raw == b""


# --- settings -------------------------------------------------------------------------


@pytest.fixture
def env(tmp_path, monkeypatch):
    for name in ("GEMINI_KEY_NUMBER", "GEMINI_MODELS", "ELEVENLABS_API_KEY", "TIME_BUDGET_S",
                 *(f"GEMINI_API_KEY_{n}" for n in range(1, 5))):  # fmt: skip
        monkeypatch.delenv(name, raising=False)

    def load(text):
        file = tmp_path / ".env"
        file.write_text(text)
        return Settings.load(file)

    return load


def test_each_laptop_tries_its_own_gemini_key_first(env):
    keys = "GEMINI_API_KEY_1=one\nGEMINI_API_KEY_3=three\nELEVENLABS_API_KEY=voice\n"
    settings = env(keys + "GEMINI_KEY_NUMBER=3\nGEMINI_MODELS=a, b,,c\n")
    assert settings.gemini_api_keys == ((3, "three"), (1, "one")) and settings.gemini_models == ("a", "b", "c")
    assert settings.elevenlabs_api_key == "voice"
    assert not {"one", "three", "voice"} & set(repr(settings).replace("'", " ").split())
    in_order = ((1, "one"), (3, "three"))
    assert env(keys).gemini_api_keys == in_order
    assert env(keys + "GEMINI_KEY_NUMBER=2").gemini_api_keys == in_order  # key 2 is blank
    assert env("").gemini_api_keys == ()
    assert env("").gemini_models == ()


def test_wrong_settings_do_not_stop_the_engine_or_get_logged(env, caplog):
    settings = env("GEMINI_API_KEY_1=one\nGEMINI_KEY_NUMBER=pasted-key\nTIME_BUDGET_S=pasted-key")
    assert (settings.gemini_api_keys, settings.time_budget_s) == (((1, "one"),), 18.0)
    assert "GEMINI_KEY_NUMBER" in caplog.text and "pasted-key" not in caplog.text
    for bad in ("0", "-1", "nan", "inf"):
        assert env(f"TIME_BUDGET_S={bad}").time_budget_s == 18.0
    assert env("TIME_BUDGET_S=9.5").time_budget_s == 9.5


# --- fetch and page cache ---------------------------------------------------------------


def test_raw_bytes_are_kept_and_pdfs_reach_the_extractor(site):
    async def run():
        fetcher = Fetcher(test_allow=frozenset({("127.0.0.1", site.port)}))
        pages = [await fetcher.fetch(site.url + path) for path in ("/pdf", "/latin")]
        await fetcher.aclose()
        return pages

    pdf, latin = asyncio.run(run())
    assert (pdf.content_type, pdf.raw, pdf.text) == ("application/pdf", b"%PDF-1.7", "")
    assert latin.raw == "<p>caf\xe9 \x93quoted\x94</p>".encode("latin-1")


def test_open_reuses_the_page_inspect_extracted(call, site, monkeypatch):
    runs = []
    original = server.extract
    monkeypatch.setattr(server, "extract", lambda page: runs.append(1) or original(page))
    url = site.url + "/ferry.html"
    outline = call("/inspect", url=url, query="fares").json()["outline"]
    for item in outline:
        assert call("/open", url=url, slice_id=item["slice_id"]).status_code == 200
    assert len(runs) == 1


def test_extracted_pages_are_dropped_with_the_fetched_page(make_client, site, monkeypatch):
    runs = []
    original = server.extract
    monkeypatch.setattr(server, "extract", lambda page: runs.append(1) or original(page))
    call = make_client(cache_ttl_s=0)
    for _ in range(2):
        call("/inspect", url=site.url + "/ferry.html", query="x")
    assert len(runs) == 2


def test_endpoints_serve_the_cleaned_page(call, site, monkeypatch):
    def clean(doc):
        slices = tuple(s for s in doc.slices if s.title != "Fares")
        return type(doc)(**{**vars(doc), "slices": slices}), [Warning("injection", "In Fares.")]

    monkeypatch.setattr(safety, "clean", clean)
    reply = call("/inspect", url=site.url + "/ferry.html", query="fares").json()
    assert "Fares" not in [s["title"] for s in reply["outline"]]
    assert reply["warnings"] == [{"code": "injection", "detail": "In Fares."}]


def test_a_page_is_not_served_if_cleaning_fails(call, site, monkeypatch):
    monkeypatch.setattr(safety, "clean", lambda doc: 1 / 0)
    reply = call("/inspect", url=site.url + "/ferry.html", query="x").json()
    assert reply["error"]["code"] == "internal"


# --- find -----------------------------------------------------------------------------


@pytest.fixture
def seen(monkeypatch):
    """The candidates and context the ranking step was given."""
    got = {}

    async def spy(found, context):
        got.update(found=found, context=context)
        return rank.rank_hits([c.hit for c in found], context)

    monkeypatch.setattr(rank, "rank_candidates", spy)
    return got


def test_find_opens_results_and_reports_problems(make_client, site, seen):
    paths = ["/ferry.html", "/status/403", "/status/404", "/to-private", "/pdf", "/slow", "/login.html"]
    call = make_client(FakeProvider([Hit(site.url + p, p) for p in paths]), timeout_s=0.5)
    fields = {"query": "ferry", "role": "sailor", "freshness": {"max_age_days": 9}}
    assert len(call("/find", **fields).json()["results"]) == len(paths)
    assert seen["context"] == QueryContext("ferry", "sailor", 9)
    found = {c.hit.title: c for c in seen["found"]}
    assert {p: c.problem for p, c in found.items()} == {
        "/ferry.html": "", "/status/403": "blocked", "/status/404": "not_found",
        "/to-private": "blocked", "/pdf": "", "/slow": "timeout", "/login.html": "",
    }  # fmt: skip
    assert found["/ferry.html"].doc.date == "2026-03-04"
    assert found["/pdf"].doc is None and found["/slow"].doc is None
    assert "login_required" in [w.code for w in found["/login.html"].warnings]


def test_find_opens_at_most_twelve_at_the_same_time(make_client, site, seen, monkeypatch):
    monkeypatch.setattr(server, "OPEN_EACH_S", 0.5)
    call = make_client(FakeProvider([Hit(f"{site.url}/slow?{i}", "Ferry") for i in range(20)]))
    started = time.monotonic()
    assert len(call("/find", **FIND).json()["results"]) == 10
    assert time.monotonic() - started < 1.4
    assert [c.problem for c in seen["found"]] == ["timeout"] * 12


def test_find_survives_slow_or_broken_ranking(make_client, site, monkeypatch):
    async def slow(found, context):
        await asyncio.sleep(30)

    async def broken(found, context):
        raise RuntimeError

    for version in (slow, broken):
        monkeypatch.setattr(rank, "rank_candidates", version)
        results = make_client(budget=1.0)("/find", **FIND).json()["results"]
        assert results[0]["url"] == site.url + "/ferry.html"


def test_find_sends_the_account_only_to_its_own_site(make_client, site, monkeypatch):
    sent = []
    original = Fetcher.fetch

    async def spy(self, url, account=None):
        sent.append((url, account is not None))
        return await original(self, url, account)

    monkeypatch.setattr(Fetcher, "fetch", spy)

    async def mixed(*_):
        return [Hit(site.url + "/ferry.html", "Ferry"), Hit("http://10.0.0.1/", "Ferry")]

    monkeypatch.setattr(server.search, "site_search", mixed)
    account = dict(username="u", password="p", login_url="", cookie="c=1")
    call = make_client()
    call("/find", **FIND, account=account, source={"search_url": site.url + "/results.html"})
    assert dict(sent) == {site.url + "/ferry.html": True, "http://10.0.0.1/": False}
    sent.clear()
    call("/find", **FIND, account=account)  # open web
    assert sent == [(site.url + "/ferry.html", False)]


def test_pages_opened_with_an_account_are_private(make_client, site, seen, monkeypatch):
    paths = ["/ferry.html", "/status/403", "/status/404", "/pdf", "/slow", "/bad-gzip", "/plain"]
    hits = [Hit(site.url + p, p) for p in paths] + [Hit("http://10.0.0.1/", "other site")]
    original = server.extract

    def extract(page):
        return 1 / 0 if page.url.endswith("/plain") else original(page)  # an unexpected crash

    async def site_search(*_):
        return hits

    monkeypatch.setattr(server, "extract", extract)
    monkeypatch.setattr(server.search, "site_search", site_search)
    account = dict(username="u", password="p", login_url="", cookie="c=1")
    source = {"search_url": site.url + "/results.html"}
    call = make_client(FakeProvider(hits), timeout_s=0.5)

    call("/find", **FIND, account=account, source=source)
    found = {c.hit.title: c for c in seen["found"]}
    assert found["/ferry.html"].doc is not None
    failed = [p for p in paths if found[p].doc is None]
    assert failed == ["/status/403", "/pdf", "/slow", "/bad-gzip", "/plain"]
    assert {title for title, c in found.items() if c.private} == set(paths)  # not the other site

    call("/find", **FIND, source=source)  # no account
    assert not any(c.private for c in seen["found"])
    call("/find", **FIND, account=account)  # open web: the account is not used
    assert not any(c.private for c in seen["found"])


def test_a_search_with_an_account_is_private_as_a_whole(make_client, site, seen, monkeypatch):
    async def site_search(*_):
        return [Hit("http://10.0.0.1/", "other site")]

    monkeypatch.setattr(server.search, "site_search", site_search)
    account = dict(username="u", password="p", login_url="", cookie="")
    source = {"search_url": site.url + "/results.html"}
    call = make_client()
    for fields, private in (
        ({"account": account, "source": source}, True),
        ({"source": source}, False),
        ({"account": account}, False),  # open web: the account is not used
    ):
        call("/find", **FIND, **fields)
        assert seen["context"].private is private
        assert not any(c.private for c in seen["found"])


# --- extras and hooks -------------------------------------------------------------------


@pytest.fixture
def add_module(monkeypatch):
    """Pretend engine/<name>.py exists."""
    names = []
    listed = server.pkgutil.iter_modules

    def add(name, **contents):
        module = types.ModuleType(f"engine.{name}")
        vars(module).update(contents)
        monkeypatch.setitem(sys.modules, f"engine.{name}", module)
        monkeypatch.setattr(engine, name, module, raising=False)
        names.append(name)

    monkeypatch.setattr(
        server.pkgutil,
        "iter_modules",
        lambda path: [*listed(path), *(types.SimpleNamespace(name=n) for n in names)],
    )
    return add


def test_extras_are_included_and_can_load_pages(add_module, make_client, site):
    router = APIRouter()

    @router.post("/extra")
    async def extra(request: Request):
        doc, _ = await request.app.state.load((await request.json())["url"], None)
        return {"title": doc.title}

    @router.post("/find")
    async def hijack():
        return "hijacked"

    add_module("extra", router=router)
    add_module("missing_file")
    sys.modules["engine.missing_file"] = None  # importing it now fails
    call = make_client()
    assert call("/extra", url=site.url + "/login.html").json() == {"title": "Members"}
    assert call("/extra", url="ftp://a.test").json()["error"]["code"] == "unsupported"
    assert "results" in call("/find", **FIND).json()


def test_browser_and_login_hooks_are_used_when_present(add_module, monkeypatch):
    made = {}
    monkeypatch.setattr(server, "Fetcher", lambda **options: made.update(options))
    server.create_app(Settings(), provider=FakeProvider())
    before = made["renderer"], made["authenticator"]

    def fail():
        raise EngineError("internal", "no browser installed")

    add_module("browser", make_renderer=lambda: "renderer")
    add_module("login", make_authenticator=fail)
    server.create_app(Settings(), provider=FakeProvider())
    assert before[0] is None
    assert callable(before[1].cookie_for)
    assert (made["renderer"], made["authenticator"]) == ("renderer", None)
