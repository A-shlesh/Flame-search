"""Unit and integration tests for Owner 4 Phase 2 (proof checker /verify)."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from arena.__main__ import run_arena
from engine import ai, proof
from engine.config import Settings
from engine.fetch import Fetcher
from engine.models import Document, Slice
from engine.server import create_app

# --- helpers ---


def make_doc(text: str, url: str = "https://site.test/policy", slice_id: str = "s1") -> Document:
    return Document(
        url=url,
        status=200,
        title="Policy",
        date="2026-01-10",
        slices=(Slice(slice_id, "section", "Policy", ("Policy",), text),),
    )


def check(claim: str, page_text: str, *, private: bool = False) -> dict:
    doc = make_doc(page_text)
    return asyncio.run(proof.verify_document(claim, doc, private=private))


# --- 20+ local verification examples ---

CASES = [
    # Direct supported claims
    ("The ferry crosses the bay every day.", "The ferry crosses the bay every day.", "supported"),
    ("An adult single costs £4.50.", "An adult single costs £4.50.", "supported"),
    ("Refunds take up to 10 business days.", "Refunds take up to 10 business days.", "supported"),
    ("The deposit is refunded unless damaged.", "The deposit is refunded unless damaged.", "supported"),
    ("The ferry does not run on Sunday.", "The ferry does not run on Sunday.", "supported"),
    ("According to a memo, the roof needs repair.", "According to a memo, the roof needs repair.", "supported"),
    # "not" and negation flips -> contradicted
    ("The ferry runs on Sunday.", "The ferry does not run on Sunday.", "contradicted"),
    ("Electric bikes are permitted on bridges.", "Electric bikes are not permitted on bridges.", "contradicted"),
    ("The storage deposit is refundable.", "The storage deposit is non-refundable.", "contradicted"),
    ("Weekend parking is free.", "Weekend parking is never free.", "contradicted"),
    ("Night access is available for guests.", "Night access is unavailable for guests.", "contradicted"),
    # Changed numbers, currencies, and units -> contradicted
    ("Replacement cards cost $14.", "Replacement cards cost $25.", "contradicted"),
    ("Standard shipping takes 5 days.", "Standard shipping takes 12 days.", "contradicted"),
    ("The annual discount is 20%.", "The annual discount is 15%.", "contradicted"),
    ("The coffee pass costs $10.", "The coffee pass costs £10.", "contradicted"),
    ("Backups are kept for 30 days.", "Backups are kept for 30 weeks.", "contradicted"),
    # "up to" and range qualifiers omitted -> NOT supported
    ("Refunds take 10 business days.", "Refunds take up to 10 business days.", "not_found"),
    ("Battery life is 18 hours.", "Battery life is up to 18 hours.", "not_found"),
    ("Teams need 5 seats.", "Teams need at least 5 seats.", "not_found"),
    ("The trial holds 100 files.", "The trial holds at most 100 files.", "not_found"),
    ("The walk takes 20 minutes.", "The walk takes approximately 20 minutes.", "not_found"),
    # "unless" / conditional exceptions omitted -> NOT supported
    ("Returns are accepted after opening.", "Returns are accepted after opening unless the seal is broken.", "not_found"),
    ("Students receive free transit passes.", "Students receive free transit passes only if enrolled full time.", "not_found"),
    # Second-hand claims -> NOT supported
    ("Winter passes include unlimited rides.", "According to a local flyer, winter passes include unlimited rides.", "not_found"),
    ("The bridge will reopen in June.", "A neighbor claimed that the bridge will reopen in June.", "not_found"),
    ("The update doubles upload speed.", "Users report that the update doubles upload speed.", "not_found"),
    # Court opinion: party argument vs court holding
    ("The deposit can be kept for 60 days.", "The defendant argued that the deposit can be kept for 60 days.", "not_found"),
    ("The deposit must be returned within 21 days.", "The plaintiff argued that the deposit could be kept. The court held that the deposit must be returned within 21 days.", "supported"),
    # Unrelated / missing claim -> not_found with no quote
    ("Space shuttles depart from pier four.", "The harbour ferry carries bicycles across the bay.", "not_found"),
]


@pytest.mark.parametrize("claim, page_text, expected", CASES)
def test_local_verification_examples(claim, page_text, expected):
    assert len(CASES) >= 20
    result = check(claim, page_text)
    assert result["verdict"] == expected, f"{claim!r} -> {result}"
    if result["quote"] is not None:
        assert result["quote"] in page_text
        assert result["link"].startswith("https://site.test/policy#:~:text=")
        assert result["slice_id"] == "s1"
    else:
        assert result["link"] is None
        assert result["slice_id"] is None


def test_court_holding_beats_party_argument_on_same_page():
    page = (
        "The landlord argued that the security deposit must be returned within 21 days.\n"
        "The court held that the security deposit must be returned within 21 days."
    )
    result = check("The security deposit must be returned within 21 days.", page)
    assert result["verdict"] == "supported"
    assert result["quote"] == "The court held that the security deposit must be returned within 21 days."


def test_long_quote_uses_start_and_end_text_fragment():
    long_sentence = (
        "The regional transit council approved extended evening ferry departures across "
        "every weekday route starting on the first Monday of autumn for all commuter pass holders "
        "and registered bicycle riders travelling between the northern terminal and central dock."
    )
    link = proof.text_fragment_link("https://site.test/news#old", long_sentence)
    assert link.startswith("https://site.test/news#:~:text=")
    assert "," in link.split("#:~:text=", 1)[1]
    assert "#old" not in link


def test_claim_with_new_number_not_on_page_is_not_supported():
    result = check("Tickets cost $12 for adults.", "Tickets are available at the booth for adults.")
    assert result["verdict"] == "not_found"


# --- AI grounding & privacy ---


def test_invented_ai_quote_is_rejected(monkeypatch):
    async def fake_ai(task, prompt, schema, timeout_s=5.0):
        return {
            "verdict": "supported",
            "quote": "This sentence was completely made up by the model.",
            "reason": "Sure thing.",
        }

    monkeypatch.setattr(ai, "ask_json", fake_ai)
    page = "Members receive a discount up to 20% on weekday rentals."
    result = check("Members receive a discount of 20% on weekday rentals.", page)
    assert result["verdict"] == "not_found"
    assert result["quote"] == page


def test_ai_cannot_mark_up_to_claim_as_supported(monkeypatch):
    page = "Members receive a discount up to 20% on weekday rentals."

    async def fake_ai(task, prompt, schema, timeout_s=5.0):
        return {"verdict": "supported", "quote": page, "reason": "Looks close."}

    monkeypatch.setattr(ai, "ask_json", fake_ai)
    result = check("Members receive a discount of 20% on weekday rentals.", page)
    assert result["verdict"] == "not_found"


def test_private_page_never_calls_ai(monkeypatch):
    called = []

    async def spy_ai(*args, **kwargs):
        called.append(True)
        return None

    monkeypatch.setattr(ai, "ask_json", spy_ai)
    page = "Members receive a discount up to 20% on weekday rentals."
    result = check("Members receive a discount of 20% on weekday rentals.", page, private=True)
    assert result["verdict"] == "not_found"
    assert called == []


# --- HTTP endpoint & arena ---


def test_verify_endpoint_end_to_end(site):
    fetcher = Fetcher(test_allow=frozenset({("127.0.0.1", site.port)}))
    app = create_app(Settings(), fetcher=fetcher)
    with TestClient(app) as client:
        ok = client.post(
            "/verify",
            json={"claim": "An adult single costs £4.50.", "url": site.url + "/ferry.html"},
        )
        assert ok.status_code == 200
        data = ok.json()
        assert data["verdict"] == "supported"
        assert data["quote"] == "An adult single costs £4.50."
        assert "#:~:text=" in data["link"]

        bad = client.post("/verify", json={"claim": "   ", "url": site.url + "/ferry.html"})
        assert bad.status_code == 400
        assert bad.json()["error"]["code"] == "unsupported"


def test_arena_scores_pass():
    scores = run_arena()
    for blocker, (passed, total, failures) in scores.items():
        assert passed == total, f"{blocker} failures: {failures}"
