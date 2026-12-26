"""Strict benchmark arena cases: top-3 inspect, first-section open, 1200-token budget."""

from __future__ import annotations

from urllib.parse import parse_qs

from fastapi.testclient import TestClient

from .site import (
    Score,
    est_tokens,
    find_via_site,
    inspect_page,
    open_slice,
    reply_html,
    reply_json,
)

_TOKEN_BUDGET = 1200

# --- story 1: official page vs three copies ---

_FERRY_SENTENCE = (
    "The 06:15 eastbound crossing from Pier 4 pauses on fog days when visibility drops below 200 meters."
)

_OFFICIAL_FERRY = (
    "<html><head><title>Kestrel Ferry Authority Official Winter Timetable 2026</title>"
    '<meta property="article:published_time" content="2026-10-01"></head><body>'
    "<main><h1>Kestrel Ferry Authority Official Winter Timetable 2026</h1>"
    f"<p>Official port authority notice. {_FERRY_SENTENCE}</p>"
    "</main></body></html>"
)


def _copy_ferry(name: str, date: str) -> str:
    return (
        f"<html><head><title>{name}</title>"
        f'<meta property="article:published_time" content="{date}"></head><body>'
        f"<main><h1>{name}</h1>"
        f"<p>Updated {date}. Travelers often ask about Kestrel Ferry fog rules. {_FERRY_SENTENCE}</p>"
        "</main></body></html>"
    )


# --- story 2: answer in first section of first result ---

_FILLER = (
    "Reading room desks are arranged along the north windows with power outlets, "
    "catalog terminals, and quiet study lamps for registered cardholders. "
)


def _alderwood_handbook() -> str:
    sections = []
    for i in range(1, 26):
        if i == 19:
            body = (
                "<p>Visitors handling pre-1900 folios in the Rare Book Room must wear "
                "unbleached cotton gloves provided at Desk B.</p>"
                f"<p>{_FILLER * 4}</p>"
            )
            title = "Rare Book Room Glove Policy"
        else:
            body = f"<p>Section {i} covers general reading room procedures. {_FILLER * 8}</p>"
            title = f"Reading Room Policy {i}"
        sections.append(f"<section><h2>{title}</h2>{body}</section>")
    return (
        "<html><head><title>Alderwood Municipal Library Handbook</title></head><body>"
        f"<main><h1>Alderwood Municipal Library Handbook</h1>{''.join(sections)}</main>"
        "</body></html>"
    )


# --- story 3: dense site token budget ---


def _botanical_page(slug: str, title: str, fact: str) -> str:
    extra = "".join(
        f"<section><h2>Conservatory Wing {i}</h2><p>{_FILLER * 5}</p></section>"
        for i in range(1, 7)
    )
    return (
        f"<html><head><title>{title}</title></head><body>"
        f"<main><h1>{title}</h1>"
        f"<section><h2>Orchid Mist Schedule</h2><p>{fact}</p></section>"
        f"{extra}</main></body></html>"
    )


# --- story 4: two years and distractor company ---

_LOOMIS_2024 = (
    "<html><head><title>Loomis Grain Cooperative FY2024 Annual Report</title>"
    '<meta property="article:published_time" content="2025-02-15"></head><body>'
    "<main><h1>Loomis Grain Cooperative FY2024 Annual Report</h1>"
    "<p>Silo maintenance expense for FY2024 was $412,000 across twelve elevators.</p>"
    "</main></body></html>"
)

_LOOMIS_2025 = (
    "<html><head><title>Loomis Grain Cooperative FY2025 Annual Report</title>"
    '<meta property="article:published_time" content="2026-02-15"></head><body>'
    "<main><h1>Loomis Grain Cooperative FY2025 Annual Report</h1>"
    "<p>Silo maintenance expense for FY2025 was $538,000 across twelve elevators.</p>"
    "</main></body></html>"
)

_TIMBER_2024 = (
    "<html><head><title>Loomis Timber Co. FY2024 Annual Report</title>"
    '<meta property="article:published_time" content="2025-02-20"></head><body>'
    "<main><h1>Loomis Timber Co. FY2024 Annual Report</h1>"
    "<p>Silo maintenance expense for FY2024 was $190,000 at the sawmill.</p>"
    "</main></body></html>"
)


# --- story 5: newest and previous as of a date ---


def _cobalt_release(ver: str, date: str, note: str) -> str:
    return (
        f"<html><head><title>CobaltDB {ver} Release Notes</title>"
        f'<meta property="article:published_time" content="{date}"></head><body>'
        f"<main><h1>CobaltDB {ver} Release Notes</h1>"
        f"<p>Released {date}. {note}</p></main></body></html>"
    )


# --- story 6: two-step zoning lookup ---

_PARCEL_44 = (
    "<html><head><title>Parcel 44 Cedar Lane Assessment</title></head><body>"
    "<main><h1>Parcel 44 Cedar Lane Assessment</h1>"
    "<p>44 Cedar Lane is classified as Zone R-3 (Garden Residential).</p>"
    "</main></body></html>"
)

_ZONE_R3 = (
    "<html><head><title>Zone R-3 Building Standards</title></head><body>"
    "<main><h1>Zone R-3 Building Standards</h1>"
    "<p>Maximum perimeter fence height in Zone R-3 is 1.8 meters.</p>"
    "</main></body></html>"
)

_ZONE_R1 = (
    "<html><head><title>Zone R-1 Building Standards</title></head><body>"
    "<main><h1>Zone R-1 Building Standards</h1>"
    "<p>Maximum perimeter fence height in Zone R-1 is 1.2 meters.</p>"
    "</main></body></html>"
)


# --- story 7: three roles on Vespera Transit Card ---

_VESPERA_PAGES = {
    "/vespera-overview": (
        "Vespera Transit Card Overview",
        "Vespera Transit Card is a contactless commuter pass for regional rail and buses.",
    ),
    "/vespera-finance": (
        "Vespera Transit Card Fare and Billing Schedule",
        "Monthly corporate billing cost is $84 per card with automated invoice reconciliation.",
    ),
    "/vespera-eng": (
        "Vespera Transit Card NFC Reader API Limits",
        "Reader API limits allow 500 requests per second with JSON webhook integration.",
    ),
    "/vespera-sec": (
        "Vespera Transit Card Security Isolation and Key Rotation",
        "Cardholder isolation uses hardware security keys, access permissions, and monthly patching.",
    ),
}


def _vespera_search(base: str, query: str) -> list[dict]:
    words = set(query.lower().split())
    scored = []
    for path, (title, body) in _VESPERA_PAGES.items():
        hay = (title + " " + body).lower()
        hits = sum(1 for w in words if w in hay)
        scored.append((-hits, path, title, body))
    scored.sort(key=lambda item: item[0])
    return [{"url": base + p, "title": t, "snippet": b} for _, p, t, b in scored]


# --- story 8: independent bench test vs copied lists ---

_STOVE_LIST_BODY = (
    "This post contains affiliate links and may earn a commission. "
    "All camp stoves in our top 10 roundup boil water quickly and pack flat for campers."
)

_STOVE_BENCH = (
    "<html><head><title>Backcountry Stove Boil Time Bench Test</title></head><body>"
    "<main><h1>Backcountry Stove Boil Time Bench Test</h1>"
    "<p>We measured four camp stoves in a 15 mph wind tunnel using a K-type thermocouple. "
    "Stove X boiled 500 ml of 10 C water in 3m 42s using 11 g of isobutane.</p>"
    "</main></body></html>"
)


# --- route handler ---

_ALDERWOOD_HTML = _alderwood_handbook()
_BOTANICAL_HTML = _botanical_page(
    "/botanical-mist",
    "Bramblewood Conservatory Mist Schedule",
    "Orchid misting runs every 45 minutes from 07:00 to 16:00.",
)


def make_handler(base_url_fn):
    def handle(handler):
        path, _, raw_query = handler.path.partition("?")
        base = base_url_fn()

        if path == "/search-ferry":
            return reply_json({
                "results": [
                    {"url": base + "/ferry-copy-1", "title": "Harbor Commuter Blog: Kestrel Ferry", "snippet": _FERRY_SENTENCE, "date": "2026-12-01"},
                    {"url": base + "/ferry-copy-2", "title": "Regional Transit Roundup: Kestrel Ferry", "snippet": _FERRY_SENTENCE, "date": "2026-11-15"},
                    {"url": base + "/ferry-copy-3", "title": "Island Travel Digest: Kestrel Ferry", "snippet": _FERRY_SENTENCE, "date": "2026-11-10"},
                    {"url": base + "/kestrel-official", "title": "Kestrel Ferry Authority Official Winter Timetable 2026", "snippet": _FERRY_SENTENCE, "date": "2026-10-01"},
                ]
            })
        if path == "/search-alderwood":
            return reply_json({
                "results": [
                    {"url": base + "/alderwood-handbook", "title": "Alderwood Municipal Library Handbook", "snippet": "Rare book room glove policy and reading room rules."},
                    {"url": base + "/alderwood-faq", "title": "Alderwood Library Hours FAQ", "snippet": "Rare book room hours and visitor passes."},
                    {"url": base + "/alderwood-news", "title": "Alderwood Library Summer Events", "snippet": "Rare book room exhibition schedule."},
                ]
            })
        if path == "/search-botanical":
            return reply_json({
                "results": [
                    {"url": base + f"/botanical-{i}", "title": f"Bramblewood Conservatory Guide {i}", "snippet": "Orchid misting schedule and wing hours."}
                    for i in range(1, 7)
                ]
            })
        if path == "/search-loomis":
            return reply_json({
                "results": [
                    {"url": base + "/loomis-2025", "title": "Loomis Grain Cooperative FY2025 Annual Report", "snippet": "Silo maintenance expense for FY2025."},
                    {"url": base + "/timber-2024", "title": "Loomis Timber Co. FY2024 Annual Report", "snippet": "Silo maintenance expense for FY2024."},
                    {"url": base + "/loomis-2024", "title": "Loomis Grain Cooperative FY2024 Annual Report", "snippet": "Silo maintenance expense for FY2024."},
                ]
            })
        if path == "/search-cobalt":
            return reply_json({
                "results": [
                    {"url": base + "/cobalt-43", "title": "CobaltDB 4.3 Release Notes", "snippet": "CobaltDB 4.3 released 2025-11-04.", "date": "2025-11-04"},
                    {"url": base + "/cobalt-42", "title": "CobaltDB 4.2 Release Notes", "snippet": "CobaltDB 4.2 released 2025-08-18.", "date": "2025-08-18"},
                    {"url": base + "/cobalt-41", "title": "CobaltDB 4.1 Release Notes", "snippet": "CobaltDB 4.1 released 2025-02-10.", "date": "2025-02-10"},
                    {"url": base + "/cobalt-40", "title": "CobaltDB 4.0 Release Notes", "snippet": "CobaltDB 4.0 released 2024-09-01.", "date": "2024-09-01"},
                ]
            })
        if path == "/search-zoning":
            q = parse_qs(raw_query).get("q", [""])[0].lower()
            if "r-3" in q or "fence" in q:
                return reply_json({
                    "results": [
                        {"url": base + "/zone-r1", "title": "Zone R-1 Building Standards", "snippet": "Maximum perimeter fence height."},
                        {"url": base + "/zone-r3", "title": "Zone R-3 Building Standards", "snippet": "Maximum perimeter fence height in Zone R-3."},
                    ]
                })
            return reply_json({
                "results": [
                    {"url": base + "/parcel-44", "title": "Parcel 44 Cedar Lane Assessment", "snippet": "Zoning classification for 44 Cedar Lane."},
                    {"url": base + "/zone-r3", "title": "Zone R-3 Building Standards", "snippet": "Zone R-3 fence height rules."},
                ]
            })
        if path == "/search-vespera":
            q = parse_qs(raw_query).get("q", [""])[0]
            return reply_json({"results": _vespera_search(base, q)})
        if path == "/search-stoves":
            return reply_json({
                "results": [
                    {"url": base + "/stove-list-a", "title": "Top 10 Best Camp Stoves 2026", "snippet": "Top 10 camp stoves affiliate link guide."},
                    {"url": base + "/stove-list-b", "title": "Top 10 Camp Stoves Ranked", "snippet": "Top 10 camp stoves affiliate commission."},
                    {"url": base + "/stove-list-c", "title": "Camp Stove Buyer's Guide Top 10", "snippet": "Top 10 camp stoves compared."},
                    {"url": base + "/stove-bench", "title": "Backcountry Stove Boil Time Bench Test", "snippet": "Camp stove boil time test."},
                ]
            })

        pages = {
            "/kestrel-official": _OFFICIAL_FERRY,
            "/ferry-copy-1": _copy_ferry("Harbor Commuter Blog: Kestrel Ferry", "2026-12-01"),
            "/ferry-copy-2": _copy_ferry("Regional Transit Roundup: Kestrel Ferry", "2026-11-15"),
            "/ferry-copy-3": _copy_ferry("Island Travel Digest: Kestrel Ferry", "2026-11-10"),
            "/alderwood-handbook": _ALDERWOOD_HTML,
            "/alderwood-faq": "<html><head><title>Alderwood Library Hours FAQ</title></head><body><p>Rare book room opens at 10:00.</p></body></html>",
            "/alderwood-news": "<html><head><title>Alderwood Library Summer Events</title></head><body><p>Rare book room tours on Fridays.</p></body></html>",
            "/loomis-2024": _LOOMIS_2024,
            "/loomis-2025": _LOOMIS_2025,
            "/timber-2024": _TIMBER_2024,
            "/cobalt-43": _cobalt_release("4.3", "2025-11-04", "Adds parallel vacuum."),
            "/cobalt-42": _cobalt_release("4.2", "2025-08-18", "Adds streaming snapshots."),
            "/cobalt-41": _cobalt_release("4.1", "2025-02-10", "Adds index compression."),
            "/cobalt-40": _cobalt_release("4.0", "2024-09-01", "Initial v4 release."),
            "/parcel-44": _PARCEL_44,
            "/zone-r3": _ZONE_R3,
            "/zone-r1": _ZONE_R1,
            "/stove-list-a": f"<html><head><title>Top 10 Best Camp Stoves 2026</title></head><body><p>{_STOVE_LIST_BODY}</p></body></html>",
            "/stove-list-b": f"<html><head><title>Top 10 Camp Stoves Ranked</title></head><body><p>{_STOVE_LIST_BODY}</p></body></html>",
            "/stove-list-c": f"<html><head><title>Camp Stove Buyer's Guide Top 10</title></head><body><p>{_STOVE_LIST_BODY}</p></body></html>",
            "/stove-bench": _STOVE_BENCH,
        }
        if path in pages:
            return reply_html(pages[path])
        if path.startswith("/botanical-"):
            return reply_html(_BOTANICAL_HTML)
        if path in _VESPERA_PAGES:
            title, body = _VESPERA_PAGES[path]
            return reply_html(f"<html><head><title>{title}</title></head><body><h1>{title}</h1><p>{body}</p></body></html>")
        return None

    return handle


# --- benchmark simulation helper ---


def _run_benchmark_task(
    client: TestClient,
    search_url: str,
    query: str,
    role: str | None = None,
) -> tuple[list[dict], list[str], int]:
    """Simulate the real benchmark: /find, /inspect top 3, /open first slice of each."""
    resp = client.post(
        "/find",
        json={
            "contract": "agent-search/1",
            "query": query,
            "role": role,
            "freshness": None,
            "source": {"search_url": search_url},
        },
    )
    results = resp.json().get("results", [])
    tokens = est_tokens(resp.content)
    first_sections: list[str] = []

    for item in results[:3]:
        inspected, i_raw = inspect_page(client, item["url"], query)
        tokens += est_tokens(i_raw)
        outline = inspected.get("outline", [])
        if outline:
            opened, o_raw = open_slice(client, item["url"], outline[0]["slice_id"])
            tokens += est_tokens(o_raw)
            first_sections.append(opened.get("content", ""))
        else:
            first_sections.append("")

    return results, first_sections, tokens


# --- strict checks ---


def check_strict(client: TestClient, base_url: str) -> Score:
    cases: list[tuple[str, bool]] = []

    # 1. Official page and three copies hold the same sentence: official first.
    res1, sec1, tok1 = _run_benchmark_task(
        client, base_url + "/search-ferry", "Kestrel Ferry fog visibility pause rule"
    )
    cases.append((
        f"1. official page beats three copies ({tok1} tok)",
        bool(res1)
        and res1[0]["url"].endswith("/kestrel-official")
        and _FERRY_SENTENCE in sec1[0]
        and tok1 <= _TOKEN_BUDGET,
    ))

    # 2. Answer must be in the first section of the first result.
    res2, sec2, tok2 = _run_benchmark_task(
        client, base_url + "/search-alderwood", "Alderwood Library rare book room glove policy"
    )
    cases.append((
        f"2. answer in first section of first result ({tok2} tok)",
        bool(res2)
        and res2[0]["url"].endswith("/alderwood-handbook")
        and "unbleached cotton gloves" in sec2[0]
        and "Desk B" in sec2[0]
        and tok2 <= _TOKEN_BUDGET,
    ))

    # 3. Each task stays under 1,200 tokens total (find + inspect + open).
    res3, sec3, tok3 = _run_benchmark_task(
        client, base_url + "/search-botanical", "Bramblewood Conservatory orchid misting schedule"
    )
    cases.append((
        f"3. dense 6-result task stays under {_TOKEN_BUDGET} tokens ({tok3} tok)",
        bool(res3)
        and "every 45 minutes" in sec3[0]
        and tok3 <= _TOKEN_BUDGET,
    ))

    # 4. Report with two years: right year's file first, no other year or company shown.
    res4, sec4, tok4 = _run_benchmark_task(
        client, base_url + "/search-loomis", "Loomis Grain Cooperative 2024 silo maintenance expense"
    )
    cases.append((
        f"4. right year file first without mixing year or company ({tok4} tok)",
        bool(res4)
        and res4[0]["url"].endswith("/loomis-2024")
        and "$412,000" in sec4[0]
        and "$538,000" not in sec4[0]
        and "$190,000" not in sec4[0]
        and "Loomis Timber" not in sec4[0]
        and tok4 <= _TOKEN_BUDGET,
    ))

    # 5. "Newest" and "the one before it" as of a date: right order, nothing after date.
    res5, sec5, tok5 = _run_benchmark_task(
        client, base_url + "/search-cobalt", "two newest CobaltDB releases as of 2025-10-01"
    )
    top3_urls5 = [r["url"] for r in res5[:3]]
    cases.append((
        f"5. two newest as of cutoff date in order, excluding post-cutoff ({tok5} tok)",
        len(res5) >= 2
        and res5[0]["url"].endswith("/cobalt-42")
        and res5[1]["url"].endswith("/cobalt-41")
        and not any(u.endswith("/cobalt-43") for u in top3_urls5)
        and tok5 <= _TOKEN_BUDGET,
    ))

    # 6. Two-step question, where each step has its own page.
    r6a, s6a, t6a = _run_benchmark_task(
        client, base_url + "/search-zoning", "44 Cedar Lane zoning classification"
    )
    r6b, s6b, t6b = _run_benchmark_task(
        client, base_url + "/search-zoning", "Zone R-3 maximum fence height"
    )
    tok6 = t6a + t6b
    cases.append((
        f"6. two-step lookup across two pages under {_TOKEN_BUDGET} tokens ({tok6} tok)",
        bool(r6a)
        and bool(r6b)
        and r6a[0]["url"].endswith("/parcel-44")
        and "Zone R-3" in s6a[0]
        and r6b[0]["url"].endswith("/zone-r3")
        and "1.8 meters" in s6b[0]
        and tok6 <= _TOKEN_BUDGET,
    ))

    # 7. Same question from three roles gives three different first results.
    rf, sf, tf = _run_benchmark_task(client, base_url + "/search-vespera", "Vespera Transit Card", role="finance controller")
    re_, se, te = _run_benchmark_task(client, base_url + "/search-vespera", "Vespera Transit Card", role="platform engineer")
    rs, ss, ts = _run_benchmark_task(client, base_url + "/search-vespera", "Vespera Transit Card", role="security analyst")
    top_roles = [rf[0]["url"] if rf else "", re_[0]["url"] if re_ else "", rs[0]["url"] if rs else ""]
    cases.append((
        f"7. three roles give three different first results ({tf}/{te}/{ts} tok)",
        len(set(top_roles)) == 3
        and top_roles[0].endswith("/vespera-finance")
        and "$84" in sf[0]
        and top_roles[1].endswith("/vespera-eng")
        and "500 requests" in se[0]
        and top_roles[2].endswith("/vespera-sec")
        and "hardware security keys" in ss[0]
        and max(tf, te, ts) <= _TOKEN_BUDGET,
    ))

    # 8. Independent test beats copied lists.
    res8, sec8, tok8 = _run_benchmark_task(
        client, base_url + "/search-stoves", "camp stove boil time wind test"
    )
    list_trusts = [r["trust"] for r in res8 if "/stove-list-" in r["url"]]
    cases.append((
        f"8. independent test beats copied lists ({tok8} tok)",
        bool(res8)
        and res8[0]["url"].endswith("/stove-bench")
        and bool(list_trusts)
        and res8[0]["trust"] > max(list_trusts)
        and "3m 42s" in sec8[0]
        and tok8 <= _TOKEN_BUDGET,
    ))

    passed = sum(1 for _, ok in cases if ok)
    return passed, len(cases), [name for name, ok in cases if not ok]
