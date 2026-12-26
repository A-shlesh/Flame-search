"""Unit and integration tests for the time machine (POST /timeline)."""

import threading
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer

from fastapi.testclient import TestClient

from engine import timeline
from engine.config import Settings
from engine.fetch import Fetcher
from engine.models import Document, Slice
from engine.server import create_app

# --- helpers ---


def _doc(text: str, url: str = "https://site.test/rules", slice_id: str = "s1") -> Document:
    return Document(
        url=url,
        status=200,
        title="Rules",
        date="2025-01-01",
        slices=(Slice(slice_id, "section", "Rules", ("Rules",), text),),
    )


def _run(text: str, query_date: str, query: str | None = None) -> dict:
    return timeline.analyze_document(_doc(text), date.fromisoformat(query_date), query=query)


class _LocalPageHandler(BaseHTTPRequestHandler):
    html = ""

    def do_GET(self):
        body = self.html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


# --- 15+ timeline cases ---


def test_01_effective_from_active_on_exact_date():
    text = "Effective from 2025-01-01, the harbour fee is $10."
    res = _run(text, "2025-01-01")
    assert res["status"] == "active"
    assert res["applied"]["kind"] == "effective"
    assert res["applied"]["date"] == "2025-01-01"
    assert res["applied"]["sentence"] == text
    assert res["future_changes"] == []


def test_02_before_effective_date_is_not_yet_effective():
    text = "Effective from 2025-06-01, the harbour fee is $10."
    res = _run(text, "2025-05-31")
    assert res["status"] == "not_yet_effective"
    assert res["applied"] is None
    assert len(res["future_changes"]) == 1
    assert res["future_changes"][0]["sentence"] == text


def test_03_amended_rule_uses_earlier_rule_before_amendment():
    text = (
        "Effective from 2025-01-01, the harbour fee is $10. "
        "Amended on 2025-04-01, the harbour fee is $15."
    )
    res = _run(text, "2025-03-15")
    assert res["status"] == "active"
    assert res["applied"]["sentence"] == "Effective from 2025-01-01, the harbour fee is $10."
    assert len(res["future_changes"]) == 1
    assert res["future_changes"][0]["kind"] == "amended"
    assert res["future_changes"][0]["date"] == "2025-04-01"


def test_04_amended_rule_applies_on_and_after_amendment_date():
    text = (
        "Effective from 2025-01-01, the harbour fee is $10. "
        "Amended on 2025-04-01, the harbour fee is $15."
    )
    res = _run(text, "2025-04-01")
    assert res["status"] == "active"
    assert res["applied"]["kind"] == "amended"
    assert res["applied"]["sentence"] == "Amended on 2025-04-01, the harbour fee is $15."
    assert res["future_changes"] == []


def test_05_amendment_with_adoption_and_effective_date_uses_effective_date():
    text = (
        "Effective from 2025-01-01, the speed limit is 30 mph. "
        "Amended on 2025-03-10, effective from 2025-05-01, the speed limit is 25 mph."
    )
    before = _run(text, "2025-04-15")
    after = _run(text, "2025-05-01")
    assert before["applied"]["date"] == "2025-01-01"
    assert after["applied"]["date"] == "2025-05-01"
    assert after["applied"]["sentence"] == (
        "Amended on 2025-03-10, effective from 2025-05-01, the speed limit is 25 mph."
    )


def test_06_suspended_until_blocks_rule_before_end_date():
    text = (
        "Effective from 2025-01-01, night ferries run hourly. "
        "Night ferries are suspended until 2025-06-01."
    )
    res = _run(text, "2025-04-15")
    assert res["status"] == "suspended"
    assert res["applied"] is None
    assert len(res["steps"]) == 2
    assert res["steps"][1]["end_date"] == "2025-06-01"


def test_07_suspended_until_resumes_rule_on_end_date():
    text = (
        "Effective from 2025-01-01, night ferries run hourly. "
        "Night ferries are suspended until 2025-06-01."
    )
    res = _run(text, "2025-06-01")
    assert res["status"] == "active"
    assert res["applied"]["sentence"] == "Effective from 2025-01-01, night ferries run hourly."


def test_08_bounded_suspension_from_start_until_end():
    text = (
        "Effective from 2025-01-01, dock access is open. "
        "Dock access is suspended from 2025-03-01 until 2025-04-01."
    )
    assert _run(text, "2025-02-15")["status"] == "active"
    assert _run(text, "2025-03-15")["status"] == "suspended"
    assert _run(text, "2025-04-01")["status"] == "active"


def test_09_repealed_rule_is_inactive_on_and_after_repeal():
    text = (
        "Effective from 2025-01-01, paper permits are issued. "
        "Paper permits were repealed on 2025-09-01."
    )
    assert _run(text, "2025-08-31")["status"] == "active"
    res = _run(text, "2025-09-01")
    assert res["status"] == "repealed"
    assert res["applied"] is None


def test_10_future_changes_lists_all_later_steps_in_order():
    text = (
        "Effective from 2025-01-01, the pass costs $20. "
        "Amended on 2025-05-01, the pass costs $25. "
        "Suspended from 2025-07-01 until 2025-08-01. "
        "Repealed on 2025-12-01."
    )
    res = _run(text, "2025-02-01")
    assert res["status"] == "active"
    assert [s["date"] for s in res["future_changes"]] == [
        "2025-05-01",
        "2025-07-01",
        "2025-12-01",
    ]
    assert [s["kind"] for s in res["future_changes"]] == ["amended", "suspended", "repealed"]


def test_11_never_guesses_missing_or_partial_dates():
    text = (
        "Effective from March 2025, the fee is $10. "
        "The rule was amended in 2025. "
        "The rule was repealed without a date. "
        "Updated on 03/04/2025 to $12."
    )
    res = _run(text, "2025-06-01")
    assert res["status"] == "not_found"
    assert res["applied"] is None
    assert res["steps"] == []


def test_12_ignores_invalid_calendar_dates():
    text = "Effective from February 30, 2025, the fee is $10. Amended on 2025-02-29, the fee is $12."
    res = _run(text, "2025-06-01")
    assert res["status"] == "not_found"
    assert res["steps"] == []


def test_13_parses_named_months_and_unambiguous_slash_dates():
    text = (
        "Effective from 15 March 2025, bikes are allowed on the pier. "
        "Amended on April 10, 2025, bikes must walk on the pier. "
        "Repealed on 20/11/2025."
    )
    r1 = _run(text, "2025-03-20")
    r2 = _run(text, "2025-05-01")
    r3 = _run(text, "2025-11-20")
    assert r1["applied"]["date"] == "2025-03-15"
    assert r2["applied"]["date"] == "2025-04-10"
    assert r3["status"] == "repealed"


def test_14_negated_keywords_and_non_rule_dates_are_ignored():
    text = (
        "Published on 2025-01-01. "
        "Effective from 2025-02-01, Sec. 4 allows small boats. "
        "This rule was not repealed on 2025-05-01."
    )
    res = _run(text, "2025-06-01")
    assert res["status"] == "active"
    assert len(res["steps"]) == 1
    assert res["applied"]["sentence"] == "Effective from 2025-02-01, Sec. 4 allows small boats."


def test_15_exact_source_sentence_and_text_fragment_link():
    sentence = 'Effective from 2025-02-01, U.S. vessels must carry "Form B" aboard.'
    doc = _doc(sentence, url="https://site.test/maritime#top")
    res = timeline.analyze_document(doc, date(2025, 3, 1))
    assert res["applied"]["sentence"] == sentence
    assert res["applied"]["link"].startswith("https://site.test/maritime#:~:text=")
    assert res["slice"]["title"] == "Timeline"
    assert sentence in res["slice"]["text"]


def test_16_post_timeline_endpoint_with_local_server():
    _LocalPageHandler.html = """<!DOCTYPE html><html><head><title>Harbour Rules</title></head><body>
    <h1>Harbour Rules</h1>
    <p>Effective from 2025-01-01, daily passes cost $10.</p>
    <p>Amended on 2025-06-01, daily passes cost $14.</p>
    <p>Daily passes are suspended from 2025-08-01 until 2025-09-01.</p>
    </body></html>"""
    server = HTTPServer(("127.0.0.1", 0), _LocalPageHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        settings = Settings(time_budget_s=10.0)
        fetcher = Fetcher(test_allow=frozenset({("127.0.0.1", port)}))
        app = create_app(settings, fetcher=fetcher)
        with TestClient(app) as client:
            res = client.post(
                "/timeline",
                json={"url": f"http://127.0.0.1:{port}/rules", "date": "2025-07-15"},
            )
            assert res.status_code == 200
            data = res.json()
            assert data["status"] == "active"
            assert data["applied"]["sentence"] == "Amended on 2025-06-01, daily passes cost $14."
            assert len(data["future_changes"]) == 1
            assert data["future_changes"][0]["kind"] == "suspended"

            bad = client.post(
                "/timeline",
                json={"url": f"http://127.0.0.1:{port}/rules", "date": "March 2025"},
            )
            assert bad.status_code == 400
            assert bad.json()["error"]["code"] == "unsupported"
    finally:
        server.shutdown()
        server.server_close()


def test_17_unrelated_rules_without_query_are_ambiguous():
    text = (
        "The gym membership of $40 is effective from 1 February 2026. "
        "The shuttle pass of $12 is effective from 1 April 2026."
    )
    res = _run(text, "2026-07-01")
    assert res["status"] == "ambiguous"
    assert res["applied"] is None
    assert len(res["steps"]) == 2


def test_18_query_picks_matching_rule_and_its_amendment():
    text = (
        "The gym membership of $40 is effective from 1 February 2026. "
        "Amended on 1 May 2026, the gym membership is $45. "
        "The shuttle pass of $12 is effective from 1 April 2026."
    )
    early = _run(text, "2026-03-01", query="gym membership")
    late = _run(text, "2026-06-01", query="gym membership")
    shuttle = _run(text, "2026-06-01", query="shuttle pass")
    assert early["status"] == "active"
    assert early["applied"]["sentence"] == "The gym membership of $40 is effective from 1 February 2026."
    assert late["status"] == "active"
    assert late["applied"]["sentence"] == "Amended on 1 May 2026, the gym membership is $45."
    assert shuttle["status"] == "active"
    assert shuttle["applied"]["sentence"] == "The shuttle pass of $12 is effective from 1 April 2026."


def test_19_broad_query_matching_two_different_rules_is_ambiguous():
    text = (
        "The winter locker charge of $20 is effective from 1 January 2026. "
        "The summer kayak charge of $35 is effective from 1 June 2026."
    )
    res = _run(text, "2026-08-01", query="charge")
    assert res["status"] == "ambiguous"
    assert res["applied"] is None
    assert len(res["steps"]) == 2


def test_20_unmatched_query_returns_not_found():
    text = "The gym membership of $40 is effective from 1 February 2026."
    res = _run(text, "2026-06-01", query="cafeteria meal plan")
    assert res["status"] == "not_found"
    assert res["applied"] is None
    assert res["steps"] == []


def test_21_post_timeline_endpoint_with_query_and_ambiguous_page():
    _LocalPageHandler.html = """<!DOCTYPE html><html><head><title>Campus Rates</title></head><body>
    <h1>Campus Rates</h1>
    <p>The parking sticker of $30 is effective from 2026-01-10.</p>
    <p>The pool badge of $15 is effective from 2026-03-10.</p>
    </body></html>"""
    server = HTTPServer(("127.0.0.1", 0), _LocalPageHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        settings = Settings(time_budget_s=10.0)
        fetcher = Fetcher(test_allow=frozenset({("127.0.0.1", port)}))
        app = create_app(settings, fetcher=fetcher)
        with TestClient(app) as client:
            amb = client.post(
                "/timeline",
                json={"url": f"http://127.0.0.1:{port}/rates", "date": "2026-05-01"},
            )
            assert amb.status_code == 200
            assert amb.json()["status"] == "ambiguous"
            assert amb.json()["applied"] is None
            assert len(amb.json()["steps"]) == 2

            picked = client.post(
                "/timeline",
                json={
                    "url": f"http://127.0.0.1:{port}/rates",
                    "date": "2026-05-01",
                    "query": "parking sticker",
                },
            )
            assert picked.status_code == 200
            assert picked.json()["status"] == "active"
            assert picked.json()["applied"]["sentence"] == "The parking sticker of $30 is effective from 2026-01-10."
    finally:
        server.shutdown()
        server.server_close()
