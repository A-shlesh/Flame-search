"""Unit and integration tests for Owner 4 Phase 2 (proof checker /verify)."""

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from arena.__main__ import run_arena
from engine import ai, extract, proof
from engine.config import Settings
from engine.fetch import Fetcher
from engine.models import Document, FetchedPage, Slice
from engine.server import create_app
from quality.claims import FALSE, PAGE, TRUE, UNSUPPORTED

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


# --- general rules: 30+ new examples ---

NEW_CASES = [
    # 1. Attribution / reported speech (never proves or contradicts the bare claim)
    ("The drug cures migraine.", "The company says the drug cures migraine.", "not_found"),
    ("The drug cures migraine.", "The company says the drug does not cure migraine.", "not_found"),
    ("The drug cures migraine.", "The drug cures migraine, the company says.", "not_found"),
    ("The drug cures migraine.", "The manufacturer claims the drug cures migraine.", "not_found"),
    ("The drug cures migraine.", "It is alleged that the drug cures migraine.", "not_found"),
    ("The drug cures migraine.", "In the vendor's view, the drug cures migraine.", "not_found"),
    ("Batteries last 20 hours.", "Officials reported batteries last 20 hours.", "not_found"),
    ("Coffee lowers blood pressure.", "A recent study suggests coffee lowers blood pressure.", "not_found"),
    ("The bridge opens Monday.", "The mayor told reporters the bridge opens Monday.", "not_found"),
    ("The bridge opens Monday.", "The bridge opens Monday, says the transit agency.", "not_found"),
    ("The update fixes the crash.", "The vendor wrote the update fixes the crash.", "not_found"),
    ("The software is immune to malware.", "The brochure advertises the software is immune to malware.", "not_found"),
    # Attribution matched in claim or non-attribution uses of speech words
    ("The company says the drug cures migraine.", "The company says the drug cures migraine.", "supported"),
    ("Small claims court handles disputes under $5,000.", "Small claims court handles disputes under $5,000.", "supported"),
    ("The annual report shows revenue rose 10%.", "The annual report shows revenue rose 10%.", "supported"),
    ("The law states that employers must pay overtime.", "The law states that employers must pay overtime.", "supported"),
    ("Members must maintain valid insurance.", "Members must maintain valid insurance.", "supported"),
    # 2. Lexical / morphological negation equivalence and contractions
    ("Refunds are not available after 30 days.", "Refunds are unavailable after 30 days.", "supported"),
    ("Refunds are unavailable after 30 days.", "Refunds are not available after 30 days.", "supported"),
    ("Refunds are available after 30 days.", "Refunds are unavailable after 30 days.", "contradicted"),
    ("The deposit is not refundable.", "The deposit is non-refundable.", "supported"),
    ("The deposit is not refundable.", "The deposit is nonrefundable.", "supported"),
    ("The clause is not enforceable.", "The clause is unenforceable.", "supported"),
    ("The pass is not transferable.", "The pass is non-transferable.", "supported"),
    ("Applicants are not eligible after age 65.", "Applicants are ineligible after age 65.", "supported"),
    ("The permit is not valid on weekends.", "The permit is invalid on weekends.", "supported"),
    ("The transfer is not legal.", "The transfer is illegal.", "supported"),
    ("The portal is not accessible without a token.", "The portal is inaccessible without a token.", "supported"),
    ("The refund is available.", "The refund is not unavailable.", "supported"),
    ("The store opens on Sunday.", "The store doesn't open on Sunday.", "contradicted"),
    ("The store does not open on Sunday.", "The store doesn't open on Sunday.", "supported"),
    ("Parking is not free on holidays.", "Parking isn't free on holidays.", "supported"),
    ("Parking is free on holidays.", "Parking isn't free on holidays.", "contradicted"),
    ("Electric bikes are not permitted on trails.", "Electric bikes are prohibited on trails.", "supported"),
    ("Electric bikes are not allowed on trails.", "Electric bikes are banned on trails.", "supported"),
    ("No refunds are given after 30 days.", "Refunds are not given after 30 days.", "supported"),
    ("Refunds are given after 30 days.", "No refunds are given after 30 days.", "contradicted"),
    ("Refunds are not available after 30 days.", "Refunds are available after 60 days.", "not_found"),
    # 3. Different facts with different numbers, times, or categories -> not_found
    ("The museum closes at 5 pm.", "The museum opens at 10 am. The cafe closes at 6 pm.", "not_found"),
    ("The museum closes at 5 pm.", "The museum closes at 6 pm.", "contradicted"),
    ("The museum opens at 10 am.", "The museum opens at 10 pm.", "contradicted"),
    ("The museum opens at 10 am.", "The museum opens at 10:00 a.m.", "supported"),
    ("The museum opens at 10 am.", "The museum opens at 10am.", "supported"),
    ("The museum opens at 9:00 am.", "The museum opens at 9:30 am.", "contradicted"),
    ("Standard shipping takes 5 days.", "Express shipping takes 2 days.", "not_found"),
    ("Shipping takes 5 days.", "Express shipping takes 2 days.", "not_found"),
    ("Tickets cost $15.", "Student tickets cost $8.", "not_found"),
    ("Members pay $10.", "Non-members pay $20.", "not_found"),
    ("The bus arrives at 9 am.", "The bus departs at 8 am.", "not_found"),
    ("Download speed is 100 Mbps.", "Upload speed is 20 Mbps.", "not_found"),
    ("The store closes at 5 pm.", "The store closes at 6 pm on Fridays.", "not_found"),
    ("Members pay $10 per month.", "Members pay $120 per year.", "not_found"),
    ("The cafe does not close at 5 pm.", "The museum closes at 5 pm.", "not_found"),
    ("The drug cures migraine.", "The drug cures headaches.", "not_found"),
    ("Revenue was $10 million.", "Revenue was $10M.", "supported"),
    ("Revenue was $10M.", "Revenue was $10B.", "contradicted"),
    ("Revenue was $10M in 2023.", "Revenue was $8M in 2022.", "not_found"),
    ("Revenue was $10M in 2023.", "Revenue was $8M in 2023.", "contradicted"),
    # 4. Different year / different action -> not_found
    ("The city banned plastic bags in 2020.", "In 2019 the city discussed plastic bags.", "not_found"),
    ("The city enacted the transit tax in 2022.", "In 2021 the city proposed the transit tax.", "not_found"),
    ("The city approved the bike lane in 2024.", "In 2023 the city reviewed the bike lane.", "not_found"),
    ("The city banned plastic bags in 2020.", "The city discussed plastic bags in 2020.", "not_found"),
    ("In 2020 the city banned plastic bags.", "In 2019 the city did not discuss plastic bags.", "not_found"),
    ("The park had 500 visitors in 2021.", "The park had 800 visitors in 2022.", "not_found"),
    ("The law took effect in 2020.", "The law took effect in 2018.", "contradicted"),
    ("The city banned plastic bags in 2020.", "The city prohibited plastic bags in 2020.", "supported"),
]


@pytest.mark.parametrize("claim, page_text, expected", NEW_CASES)
def test_new_general_rule_examples(claim, page_text, expected):
    assert len(NEW_CASES) >= 20
    result = check(claim, page_text)
    assert result["verdict"] == expected, f"{claim!r} on {page_text!r} -> {result}"
    if result["quote"] is not None:
        assert result["quote"] in page_text


# --- real extracted HTML pages & court opinions ---


def _doc_from_html(html: str, url: str = "https://example.test/page") -> Document:
    page = FetchedPage(url=url, status=200, content_type="text/html", text=html)
    return extract.extract(page)


def _assert_verbatim(result: dict, doc: Document) -> None:
    if result["quote"] is not None:
        assert any(result["quote"] in s.text for s in doc.slices), f"quote not on page: {result}"


def test_real_ferry_html_page():
    html = (Path(__file__).parent / "pages" / "ferry.html").read_text(encoding="utf-8")
    doc = _doc_from_html(html, "https://site.test/ferry.html")

    checks = [
        ("An adult single costs £4.50.", "supported"),
        ("An adult single costs £9.00.", "contradicted"),
        ("The ferry crosses the bay every day.", "supported"),
        ("The ferry does not cross the bay every day.", "contradicted"),
        ("Children under 12 travel free.", "contradicted"),
        ("The harbour museum closes at 5 pm.", "not_found"),
    ]
    for claim, expected in checks:
        result = asyncio.run(proof.verify_document(claim, doc, private=True))
        assert result["verdict"] == expected, f"{claim!r} -> {result}"
        _assert_verbatim(result, doc)


def test_realistic_health_and_policy_html_page():
    html = """<!DOCTYPE html><html><head><title>Product Notice</title></head><body>
    <nav><a href="/">Home</a></nav>
    <h1>ReliefPlus Overview</h1>
    <p>The company says the drug cures migraine. Clinical trials are still ongoing.</p>
    <h2>Returns</h2>
    <p>Refunds are unavailable after 30 days. Exchanges require the original receipt.</p>
    <p>The museum opens at 10 am. The cafe closes at 6 pm.</p>
    <p>In 2019 the city discussed plastic bags. Residents attended three meetings.</p>
    <footer><p>Copyright 2026 Example.</p></footer>
    </body></html>"""
    doc = _doc_from_html(html, "https://site.test/notice")

    checks = [
        ("The drug cures migraine.", "not_found"),
        ("Refunds are not available after 30 days.", "supported"),
        ("Refunds are available after 30 days.", "contradicted"),
        ("The museum closes at 5 pm.", "not_found"),
        ("The city banned plastic bags in 2020.", "not_found"),
    ]
    for claim, expected in checks:
        result = asyncio.run(proof.verify_document(claim, doc, private=True))
        assert result["verdict"] == expected, f"{claim!r} -> {result}"
        _assert_verbatim(result, doc)


def test_realistic_court_opinion_html_page():
    html = """<!DOCTYPE html><html><head><title>Harbor Corp. v. Rivera</title></head><body>
    <h1>Harbor Corp. v. Rivera, No. 22-410</h1>
    <p>Counsel for the defendant argued the landlord may retain the deposit for 60 days.</p>
    <p>The defendant also argued that the landlord is not liable for mold.</p>
    <p>The plaintiff's argument that the fee is unlawful was considered by the judge.</p>
    <p>The court rejected the plaintiff's argument that the late fee is unlawful.</p>
    <p>In Smith v. Jones, 500 U.S. 123 (2020), the court held that the landlord must return the deposit within 21 days.</p>
    <p>We hold that refunds are unavailable after 30 days.</p>
    </body></html>"""
    doc = _doc_from_html(html, "https://courts.test/harbor-v-rivera")

    checks = [
        ("The landlord may retain the deposit for 60 days.", "not_found"),
        ("The landlord is not liable for mold.", "not_found"),
        ("The landlord is liable for mold.", "not_found"),
        ("The fee is unlawful.", "not_found"),
        ("The late fee is unlawful.", "not_found"),
        ("The landlord must return the deposit within 21 days.", "supported"),
        ("The landlord must return the deposit within 30 days.", "contradicted"),
        ("Refunds are not available after 30 days.", "supported"),
        ("Refunds are available after 30 days.", "contradicted"),
    ]
    for claim, expected in checks:
        result = asyncio.run(proof.verify_document(claim, doc, private=True))
        assert result["verdict"] == expected, f"{claim!r} -> {result}"
        _assert_verbatim(result, doc)


def test_ai_cannot_upgrade_attribution_or_different_fact_to_contradicted(monkeypatch):
    page = "The company says the drug does not cure migraine."

    async def fake_ai(task, prompt, schema, timeout_s=5.0):
        return {"verdict": "contradicted", "quote": page, "reason": "Opposite."}

    monkeypatch.setattr(ai, "ask_json", fake_ai)
    result = check("The drug cures migraine.", page)
    assert result["verdict"] == "not_found"
    assert result["quote"] == page


# --- other wording: a miss is fine, a wrong "supported" never is ---


def _check(claim, text):
    page = Document("https://fern.test/", 200, "Fern", None, (Slice("s-1", "section", "Fern", ("Fern",), text),))
    return asyncio.run(proof.verify_document(claim, page))


@pytest.mark.parametrize("claim", TRUE[::2])
def test_a_true_claim_is_never_contradicted(claim):
    assert _check(claim, PAGE)["verdict"] != "contradicted"


@pytest.mark.parametrize("claim", FALSE[::2] + UNSUPPORTED[::2])
def test_a_false_or_unsupported_claim_is_never_supported(claim):
    assert _check(claim, PAGE)["verdict"] != "supported"


@pytest.mark.parametrize("claim, text, sentence", [
    ("Browsers must keep fifty cookies for a domain.", "Trains are late. Keep at least 50 cookies per domain.", "Keep at least 50 cookies per domain."),
    ("富士山は高い山です", "東京は首都です。富士山の高さは3776メートルです。", "富士山の高さは3776メートルです。"),
    ("ताजमहल शाहजहाँ ने बनवाया", "गंगा एक नदी है। ताजमहल का निर्माण शाहजहाँ ने कराया।", "ताजमहल का निर्माण शाहजहाँ ने कराया।"),
])
def test_an_unsure_check_gives_the_closest_sentences(claim, text, sentence):
    reply = _check(claim, text)
    assert reply["verdict"] == "not_found" and reply["closest"][0].strip() == sentence
