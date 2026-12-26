"""Arena cases for Owner 2: Blocker 4 (locked pages) and Blocker 8 (slow road / JS pages)."""

from __future__ import annotations

import asyncio
import re
from statistics import median
from time import perf_counter
from urllib.parse import parse_qs

from fastapi.testclient import TestClient

from engine.browser import Browser
from engine.fetch import Fetcher

from .site import (
    Score,
    find_via_site,
    inspect_page,
    open_all_text,
    reply_html,
    reply_json,
    reply_text,
)

# --- Blocker 4: club forum ---

_CSRF = "garden_csrf_88x"
_PASS = "mulch2026"


def _forum_page(user: str, number: int) -> str:
    start = 1 + (number - 1) * 5
    items = "".join(
        f"<p>[{user}] Reply {i}: Seed swap table {i} opens Saturday at 10:{i:02d}.</p>"
        for i in range(start, min(15, start + 5))
    )
    nxt = {
        1: '<a rel="next" href="?page=2">Next page</a>',
        2: '<a href="?page=3">Next »</a>',
    }.get(number, "")
    return f"<html><head><title>Seed Swap Thread</title></head><body><main><h1>Seed Swap Thread</h1>{items}<nav>{nxt}</nav></main></body></html>"


def _parse_cookie(header: str) -> dict[str, str]:
    pairs = {}
    for part in header.split(";"):
        if "=" in part:
            k, v = part.strip().split("=", 1)
            pairs[k] = v
    return pairs


# --- Blocker 8: plain, embedded and JS pages ---

_PLAIN_HTML = (
    "<html><head><title>Sunrise Trail Hours</title></head><body>"
    "<main><h1>Sunrise Trail Hours</h1>"
    "<p>Sunrise trail opens at 05:30 daily and closes thirty minutes after sunset.</p>"
    "</main><script>void 0</script></body></html>"
)

_NEXT_DATA_HTML = (
    "<html><head><title>Starter Ratio</title></head><body>"
    '<div id="root"></div>'
    '<script id="__NEXT_DATA__" type="application/json">'
    '{"props":{"pageProps":{"article":{"body":"Feed 1:2:2 every morning with warm water."}}}}'
    "</script></body></html>"
)

_JSON_LD_HTML = (
    "<html><head><title>Water Notice</title></head><body>"
    '<script type="application/ld+json">'
    '{"@type":"Article","articleBody":"Water shutoff on Tuesday from 09:00 to 12:00."}'
    "</script></body></html>"
)

_JS_APP_HTML = (
    "<html><head><title>Community Board</title></head><body>"
    "<header>Board</header>"
    '<main id="root">Loading...</main>'
    '<img src="/banner.png" alt="banner">'
    '<script src="/board.js"></script>'
    "</body></html>"
)

_BOARD_JS = """
async function loadBoard() {
    const res = await fetch('/board-data');
    const txt = await res.text();
    document.querySelector('main').textContent = txt;
}
setTimeout(loadBoard, 120);
"""

_JS_REDIRECT_HTML = (
    "<html><head><title>Redirect Probe</title></head><body>"
    "<main>Loading...</main>"
    "<script>"
    "fetch('/blocked-hop').then(() => {"
    "  document.querySelector('main').textContent = 'LEAKED';"
    "}).catch(() => {"
    "  document.querySelector('main').textContent = 'Redirect blocked';"
    "});"
    "</script></body></html>"
)


# --- route handler ---


def make_handler(base_url_fn):
    def handle(handler):
        raw_path = handler.path
        path, _, query = raw_path.partition("?")
        cookies = _parse_cookie(handler.headers.get("Cookie", ""))

        if handler.command == "POST" and path == "/auth":
            length = int(handler.headers.get("Content-Length", "0"))
            form = parse_qs(handler.rfile.read(length).decode("utf-8"))
            user = form.get("member", [""])[0]
            pw = form.get("pin", [""])[0]
            csrf = form.get("csrf", [""])[0]
            if cookies.get("pre") != "ok" or csrf != _CSRF or pw != _PASS or not user:
                return reply_html("<h1>Forbidden</h1>", status=403)
            return reply_html(
                "",
                status=303,
                Location="/seed-swap",
                Set_Cookie=f"club_sid={user}; HttpOnly; Path=/",
            )

        if path == "/login":
            return reply_html(
                '<form method="POST" action="/auth">'
                f'<input type="hidden" name="csrf" value="{_CSRF}">'
                '<input type="text" name="member">'
                '<input type="password" name="pin">'
                "</form>",
                Set_Cookie="pre=ok; Path=/auth",
            )
        if path == "/club-search":
            if "club_sid" not in cookies:
                return reply_html("<h1>Sign in required</h1>")
            base = base_url_fn()
            return reply_json({
                "results": [
                    {
                        "url": base + "/seed-swap",
                        "title": "Seed Swap Thread",
                        "snippet": "Fourteen replies about heirloom tomato and sunflower seeds.",
                    }
                ]
            })
        if path == "/seed-swap":
            user = cookies.get("club_sid")
            if not user:
                return reply_html("<h1>Sign in required</h1><p>Please log in to view this thread.</p>")
            num = int(parse_qs(query).get("page", ["1"])[0])
            return reply_html(_forum_page(user, num))
        if path == "/missing-thread":
            return reply_html("<h1>Page not found</h1><p>No such topic.</p>")
        if path == "/empty-shell":
            return reply_html("<html><body><div id='root'>Loading...</div></body></html>")
        if path == "/trail-hours":
            return reply_html(_PLAIN_HTML)
        if path == "/next-recipe":
            return reply_html(_NEXT_DATA_HTML)
        if path == "/ld-notice":
            return reply_html(_JSON_LD_HTML)
        if path == "/js-board":
            return reply_html(_JS_APP_HTML)
        if path == "/board.js":
            return reply_text(_BOARD_JS)
        if path == "/board-data":
            who = cookies.get("club_sid", "guest")
            return reply_text(f"Workshop starts at 14:15 for room B. Viewer: {who}.")
        if path == "/banner.png":
            return reply_text("should-not-load")
        if path == "/js-redirect":
            return reply_html(_JS_REDIRECT_HTML)
        if path == "/blocked-hop":
            return reply_html("", status=302, Location="http://127.0.0.1:1/secret")
        return None

    return handle


def _account(user: str, password: str = _PASS) -> dict[str, str]:
    return {"username": user, "password": password, "login_url": "/login", "cookie": ""}


# --- checks ---


def check_blocker_4(client: TestClient, base_url: str) -> Score:
    cases: list[tuple[str, bool]] = []
    thread_url = base_url + "/seed-swap"

    ins_anon, _ = inspect_page(client, thread_url, "seed swap reply")
    anon_codes = {w["code"] for w in ins_anon.get("warnings", [])}
    cases.append((
        "unauthenticated thread reports login_required",
        "login_required" in anon_codes,
    ))

    ins_bad, _ = inspect_page(client, thread_url, "seed swap reply", account=_account("maple", "wrong"))
    bad_codes = {w["code"] for w in ins_bad.get("warnings", [])}
    cases.append((
        "wrong password reports login_required",
        "login_required" in bad_codes,
    ))

    maple_text, maple_warnings, _ = open_all_text(
        client, thread_url, "seed swap reply", account=_account("maple")
    )
    maple_nums = [int(n) for n in re.findall(r"\[maple\] Reply (\d+):", maple_text)]
    cases.append((
        "login + pagination returns all 14 replies",
        sorted(set(maple_nums)) == list(range(1, 15))
        and "login_required" not in {w["code"] for w in maple_warnings},
    ))

    birch_text, _, _ = open_all_text(
        client, thread_url, "seed swap reply", account=_account("birch")
    )
    birch_nums = [int(n) for n in re.findall(r"\[birch\] Reply (\d+):", birch_text)]
    cases.append((
        "sessions stay separate per account",
        sorted(set(birch_nums)) == list(range(1, 15)) and "[maple]" not in birch_text,
    ))

    found = find_via_site(
        client, base_url + "/club-search", "seed swap", account=_account("maple")
    )
    top_url = found["results"][0]["url"] if found.get("results") else ""
    cases.append((
        "/find works with login and does not leak secrets",
        top_url == thread_url and _PASS not in str(found) and _CSRF not in str(found),
    ))

    ins_404, _ = inspect_page(client, base_url + "/missing-thread", "topic")
    cases.append((
        "soft 200 not-found page reports not_found warning",
        "not_found" in {w["code"] for w in ins_404.get("warnings", [])},
    ))

    ins_shell, _ = inspect_page(client, base_url + "/empty-shell", "topic")
    cases.append((
        "empty Loading shell reports partial warning",
        "partial" in {w["code"] for w in ins_shell.get("warnings", [])},
    ))

    passed = sum(1 for _, ok in cases if ok)
    return passed, len(cases), [name for name, ok in cases if not ok]


def check_blocker_8(
    client: TestClient, base_url: str, renderer: Browser, requests: list[tuple[str, str]], port: int
) -> Score:
    cases: list[tuple[str, bool]] = []

    plain_text, _, _ = open_all_text(client, base_url + "/trail-hours", "opening time")
    next_text, _, _ = open_all_text(client, base_url + "/next-recipe", "starter ratio")
    ld_text, _, _ = open_all_text(client, base_url + "/ld-notice", "water shutoff")
    cases.append((
        "plain and embedded pages never launch a browser",
        "05:30" in plain_text
        and "Feed 1:2:2" in next_text
        and "09:00 to 12:00" in ld_text
        and renderer.driver is None,
    ))

    # Clear request log before checking the JS page so banner.png is measured cleanly.
    requests.clear()
    js_text, _, _ = open_all_text(
        client,
        base_url + "/js-board",
        "workshop room",
        account={"username": "", "password": "", "login_url": "", "cookie": "club_sid=pine"},
    )
    hit_paths = [p for _, p in requests]
    cases.append((
        "JS SPA renders content, keeps cookie, and blocks images",
        "14:15 for room B" in js_text
        and "Viewer: pine" in js_text
        and "/banner.png" not in hit_paths,
    ))

    redir_text, _, _ = open_all_text(client, base_url + "/js-redirect", "redirect")
    cases.append((
        "browser blocks unsafe redirect target",
        "Redirect blocked" in redir_text and "LEAKED" not in redir_text,
    ))

    # Use a dedicated Browser on this event loop; the app's renderer belongs to TestClient's loop.
    async def measure_speedup() -> float:
        bench_renderer = Browser()
        fetcher = Fetcher(
            renderer=bench_renderer,
            test_allow=frozenset({("127.0.0.1", port)}),
            cache_ttl_s=0,
        )
        url = base_url + "/trail-hours"
        try:
            await bench_renderer.start()
            direct_times, browser_times = [], []
            for _ in range(5):
                t0 = perf_counter()
                page = await fetcher.fetch(url)
                direct_times.append(perf_counter() - t0)
                t0 = perf_counter()
                await bench_renderer.run(page, fetcher._client, "", None, 200_000)
                browser_times.append(perf_counter() - t0)
            return median(browser_times) / median(direct_times)
        finally:
            await fetcher.aclose()
            await bench_renderer.aclose()

    try:
        ratio = asyncio.run(measure_speedup())
        cases.append((
            f"plain HTTP is at least 3x faster than warm browser ({ratio:.1f}x)",
            ratio >= 3.0,
        ))
    except ImportError:
        cases.append(("plain HTTP is at least 3x faster than warm browser (playwright missing)", False))
    except Exception as exc:
        cases.append((f"plain HTTP is at least 3x faster than warm browser ({type(exc).__name__})", False))

    passed = sum(1 for _, ok in cases if ok)
    return passed, len(cases), [name for name, ok in cases if not ok]
