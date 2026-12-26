"""Arena cases for Owner 3: Blocker 5 (old pages win), Blocker 6 (spam), and Blocker 9 (roles)."""

from __future__ import annotations

from urllib.parse import parse_qs

from fastapi.testclient import TestClient

from .site import Score, find_via_site, inspect_page, reply_html, reply_json

# --- Blocker 5 pages: dates, superseded docs, originals vs fresh copies ---

_OLD_TUTORIAL = (
    "<html><head><title>Complete Guide to Riverway Bike Pass Rates</title>"
    '<meta property="article:published_time" content="2021-03-10"></head><body>'
    "<h1>Complete Guide to Riverway Bike Pass Rates</h1>"
    "<p>Published 2021-03-10. This popular tutorial covers Riverway bike pass v1 rates "
    "at $12 per month for weekday riders.</p></body></html>"
)

_NEW_DOCS = (
    "<html><head><title>Riverway Bike Pass Current Tariff v3</title>"
    '<meta property="article:modified_time" content="2026-11-20"></head><body>'
    "<h1>Riverway Bike Pass Current Tariff v3</h1>"
    "<p>Updated 2026-11-20. Current Riverway bike pass v3 tariff is $18 per month "
    "for weekday riders.</p></body></html>"
)

_ARCHIVED_RULES = (
    "<html><head><title>Archived Harbor Permit Rules</title></head><body>"
    "<h1>Archived Harbor Permit Rules</h1>"
    "<p>This page is outdated and has been replaced by the 2026 edition. "
    "Old harbor permit fee was $15.</p></body></html>"
)

_CURRENT_RULES = (
    "<html><head><title>Harbor Permit Rules 2026</title>"
    '<meta property="article:published_time" content="2026-10-15"></head><body>'
    "<h1>Harbor Permit Rules 2026</h1>"
    "<p>Effective 2026-10-15. Current harbor permit fee is $25 per season.</p></body></html>"
)

_UNDATED_NOTE = (
    "<html><head><title>Canal Lock Notes</title></head><body>"
    "<h1>Canal Lock Notes</h1>"
    "<p>Boats wait in the south basin until the green beacon flashes twice.</p>"
    "</body></html>"
)

_FRESH_NOTE = (
    "<html><head><title>Canal Lock Schedule 2026</title>"
    '<meta property="article:published_time" content="2026-12-01"></head><body>'
    "<h1>Canal Lock Schedule 2026</h1>"
    "<p>Winter lock hours begin at 07:00 and close at 18:00.</p></body></html>"
)

_STALE_NOTE = (
    "<html><head><title>Canal Lock Schedule 2020</title>"
    '<meta property="article:published_time" content="2020-01-15"></head><body>'
    "<h1>Canal Lock Schedule 2020</h1>"
    "<p>Lock hours begin at 08:00 and close at 17:00.</p></body></html>"
)

_FRESH_COPY = (
    "<html><head><title>Top 10 Summary of Brisket Noise Ordinance</title>"
    '<meta property="article:published_time" content="2026-12-20"></head><body>'
    "<h1>Top 10 Summary of Brisket Noise Ordinance</h1>"
    "<p>Updated 2026-12-20. Affiliate link roundup summarizing Brisket noise ordinance "
    "quiet hours copied from older blog posts.</p></body></html>"
)

_OLD_ORIGINAL = (
    "<html><head><title>Brisket Noise Ordinance Official Text</title>"
    '<meta property="article:published_time" content="2024-02-01"></head><body>'
    "<h1>Brisket Noise Ordinance Official Text</h1>"
    "<p>Published 2024-02-01. Primary municipal ordinance text: quiet hours in Brisket "
    "run from 22:00 to 07:00. We measured 55 dB at the lot line.</p></body></html>"
)

# --- Blocker 6 pages: measured blog vs copied lists, unavailable pages, exact case ---

_LISTICLE_BODY = (
    "We gathered popular picks for campers and commuters seeking thermal bottles. "
    "This page may earn an affiliate commission on purchases made through our links. "
    "All models claim good heat retention and come in standard colors."
)

_MEASURED_BLOG = (
    "<html><head><title>Trail Flask Heat Loss Notes</title></head><body>"
    "<h1>Trail Flask Heat Loss Notes</h1>"
    "<p>We measured three thermal bottles in an ice bath over 8 hours using a calibrated "
    "thermocouple logged every 5 minutes. Steel retained 64.5 C, glass retained 51.2 C, "
    "and plastic dropped to 38.0 C.</p></body></html>"
)

_GOOD_KILN = (
    "<html><head><title>Kiln Firing Reference</title></head><body>"
    "<h1>Kiln Firing Reference</h1>"
    "<p>Cone 6 stoneware glazes mature at 1222 C with a 15-minute hold.</p></body></html>"
)

_LOCKED_KILN = (
    "<html><head><title>Sign in required</title></head><body>"
    "<h1>Sign in required</h1>"
    '<form><input type="password" name="pw"></form></body></html>'
)

_CASE_CITE = (
    "<html><head><title>Weekly Law Roundup</title></head><body>"
    "<h1>Weekly Law Roundup</h1>"
    "<p>Commentators briefly cited Alder v. Beacon while discussing lease disputes.</p>"
    "</body></html>"
)

_CASE_OPINION = (
    "<html><head><title>Alder v. Beacon (2025)</title></head><body>"
    "<h1>Alder v. Beacon (2025)</h1>"
    "<p>Opinion decided 2025-04-12. The court held that written notice must be mailed "
    "30 days before termination.</p></body></html>"
)


# --- Blocker 9 pages: role-aware storage documentation ---

_CLOUD_PAGES = {
    "/cloud-overview": (
        "Skyvault Product Overview",
        "Skyvault stores files for teams around the world with simple setup and reliable uptime.",
    ),
    "/cloud-billing": (
        "Skyvault Pricing and Billing Fees",
        "Monthly storage cost is $0.021 per GB. Egress billing fees apply above 1 TB per month.",
    ),
    "/cloud-api": (
        "Skyvault API Limits and Integration",
        "API limits allow 2,500 requests per second with multipart upload implementation and SDK integration.",
    ),
    "/cloud-security": (
        "Skyvault Security Isolation and Permissions",
        "Tenant isolation uses per-bucket keys, IAM permissions, and monthly vulnerability patching.",
    ),
    "/cloud-facilities": (
        "Skyvault Facilities Power and Cooling",
        "Facilities planner guide covering rack power density, aisle cooling, and floor load.",
    ),
}


def _cloud_search_results(base: str, query: str) -> list[dict]:
    words = set(query.lower().split())
    scored = []
    for path, (title, snippet) in _CLOUD_PAGES.items():
        hay = (title + " " + snippet).lower()
        hits = sum(1 for w in words if w in hay)
        scored.append((-hits, path, title, snippet))
    scored.sort(key=lambda item: item[0])
    return [
        {"url": base + path, "title": title, "snippet": snippet}
        for _, path, title, snippet in scored
    ]


# --- route handler ---


def make_handler(base_url_fn):
    def handle(handler):
        path, _, raw_query = handler.path.partition("?")
        base = base_url_fn()

        if path == "/search-cloud":
            q = parse_qs(raw_query).get("q", [""])[0]
            return reply_json({"results": _cloud_search_results(base, q)})

        if path == "/search-tariff":
            return reply_json({
                "results": [
                    {
                        "url": base + "/old-tutorial",
                        "title": "Complete Guide to Riverway Bike Pass Rates",
                        "snippet": "Popular tutorial on Riverway bike pass rates ($12, v1).",
                        "date": "2021-03-10",
                    },
                    {
                        "url": base + "/new-docs",
                        "title": "Riverway Bike Pass Current Tariff v3",
                        "snippet": "Current Riverway bike pass v3 tariff rates ($18).",
                        "date": "2026-11-20",
                    },
                ]
            })
        if path == "/search-permit":
            return reply_json({
                "results": [
                    {
                        "url": base + "/archived-rules",
                        "title": "Archived Harbor Permit Rules",
                        "snippet": "Outdated harbor permit rules replaced by 2026 edition.",
                        "date": "2022-05-01",
                    },
                    {
                        "url": base + "/current-rules",
                        "title": "Harbor Permit Rules 2026",
                        "snippet": "Current harbor permit fee for 2026.",
                        "date": "2026-10-15",
                    },
                ]
            })
        if path == "/search-canal":
            return reply_json({
                "results": [
                    {
                        "url": base + "/stale-note",
                        "title": "Canal Lock Schedule 2020",
                        "snippet": "Canal lock hours 2020.",
                        "date": "2020-01-15",
                    },
                    {
                        "url": base + "/undated-note",
                        "title": "Canal Lock Notes",
                        "snippet": "General canal lock waiting notes.",
                    },
                    {
                        "url": base + "/fresh-note",
                        "title": "Canal Lock Schedule 2026",
                        "snippet": "Canal lock hours for winter 2026.",
                        "date": "2026-12-01",
                    },
                ]
            })
        if path == "/search-noise":
            return reply_json({
                "results": [
                    {
                        "url": base + "/fresh-copy",
                        "title": "Top 10 Summary of Brisket Noise Ordinance",
                        "snippet": "Affiliate link roundup summarizing Brisket noise ordinance.",
                        "date": "2026-12-20",
                    },
                    {
                        "url": base + "/old-original",
                        "title": "Brisket Noise Ordinance Official Text",
                        "snippet": "Primary Brisket noise ordinance quiet hours text.",
                        "date": "2024-02-01",
                    },
                ]
            })
        if path == "/search-bottles":
            return reply_json({
                "results": [
                    {
                        "url": base + "/list-1",
                        "title": "Top 10 Best Thermal Bottles 2026",
                        "snippet": "Top 10 thermal bottles affiliate link guide.",
                    },
                    {
                        "url": base + "/list-2",
                        "title": "Top 10 Thermal Bottles Reviewed",
                        "snippet": "Top 10 thermal bottles with affiliate commission.",
                    },
                    {
                        "url": base + "/list-3",
                        "title": "Top 10 Insulated Flasks Ranked",
                        "snippet": "Top 10 thermal bottles ranked list.",
                    },
                    {
                        "url": base + "/lab-notes",
                        "title": "Trail Flask Heat Loss Notes",
                        "snippet": "Thermal bottles heat loss test log.",
                    },
                ]
            })
        if path == "/search-kiln":
            return reply_json({
                "results": [
                    {"url": base + "/dead-page", "title": "Kiln Firing Table Dead", "snippet": "Cone 6 kiln firing."},
                    {"url": base + "/blocked-page", "title": "Kiln Firing Blocked", "snippet": "Cone 6 kiln firing."},
                    {"url": base + "/locked-page", "title": "Kiln Firing Members", "snippet": "Cone 6 kiln firing."},
                    {"url": base + "/good-page", "title": "Kiln Firing Reference", "snippet": "Cone 6 kiln firing temperatures."},
                ]
            })
        if path == "/search-case":
            return reply_json({
                "results": [
                    {
                        "url": base + "/case-cite",
                        "title": "Weekly Law Roundup",
                        "snippet": "Discusses Alder v. Beacon briefly.",
                    },
                    {
                        "url": base + "/case-opinion",
                        "title": "Alder v. Beacon (2025)",
                        "snippet": "Opinion in Alder v. Beacon (2025).",
                    },
                ]
            })

        pages = {
            "/old-tutorial": _OLD_TUTORIAL,
            "/new-docs": _NEW_DOCS,
            "/archived-rules": _ARCHIVED_RULES,
            "/current-rules": _CURRENT_RULES,
            "/undated-note": _UNDATED_NOTE,
            "/fresh-note": _FRESH_NOTE,
            "/stale-note": _STALE_NOTE,
            "/fresh-copy": _FRESH_COPY,
            "/old-original": _OLD_ORIGINAL,
            "/list-1": f"<html><head><title>Top 10 Best Thermal Bottles 2026</title></head><body><p>{_LISTICLE_BODY}</p></body></html>",
            "/list-2": f"<html><head><title>Top 10 Thermal Bottles Reviewed</title></head><body><p>{_LISTICLE_BODY}</p></body></html>",
            "/list-3": f"<html><head><title>Top 10 Insulated Flasks Ranked</title></head><body><p>{_LISTICLE_BODY}</p></body></html>",
            "/lab-notes": _MEASURED_BLOG,
            "/good-page": _GOOD_KILN,
            "/locked-page": _LOCKED_KILN,
            "/case-cite": _CASE_CITE,
            "/case-opinion": _CASE_OPINION,
        }
        if path in pages:
            return reply_html(pages[path])
        if path in _CLOUD_PAGES:
            title, body = _CLOUD_PAGES[path]
            return reply_html(f"<html><head><title>{title}</title></head><body><h1>{title}</h1><p>{body}</p></body></html>")
        if path == "/dead-page":
            return reply_html("<h1>Not found</h1>", status=404)
        if path == "/blocked-page":
            return reply_html("<h1>Forbidden</h1>", status=403)
        return None

    return handle


# --- checks ---


def check_blocker_5(client: TestClient, base_url: str) -> Score:
    cases: list[tuple[str, bool]] = []

    res = find_via_site(client, base_url + "/search-tariff", "Riverway bike pass rates", max_age_days=180)
    urls = [r["url"] for r in res.get("results", [])]
    cases.append((
        "new current docs beat old popular tutorial",
        len(urls) >= 2 and urls[0].endswith("/new-docs"),
    ))

    res = find_via_site(client, base_url + "/search-permit", "harbor permit rules fee")
    urls = [r["url"] for r in res.get("results", [])]
    ins_old, _ = inspect_page(client, base_url + "/archived-rules", "permit fee")
    old_codes = {w["code"] for w in ins_old.get("warnings", [])}
    cases.append((
        "current permit page beats archived page and archived warns outdated",
        len(urls) >= 2 and urls[0].endswith("/current-rules") and "outdated" in old_codes,
    ))

    res = find_via_site(client, base_url + "/search-noise", "Brisket noise ordinance quiet hours")
    urls = [r["url"] for r in res.get("results", [])]
    cases.append((
        "older original source beats fresh affiliate copy",
        len(urls) >= 2 and urls[0].endswith("/old-original"),
    ))

    res = find_via_site(client, base_url + "/search-canal", "canal lock schedule", max_age_days=90)
    results = res.get("results", [])
    urls = [r["url"] for r in results]
    undated = next((r for r in results if r["url"].endswith("/undated-note")), None)
    cases.append((
        "fresh page beats stale page under max_age_days and undated stays None",
        urls
        and urls[0].endswith("/fresh-note")
        and (undated is None or undated["date"] is None),
    ))

    passed = sum(1 for _, ok in cases if ok)
    return passed, len(cases), [name for name, ok in cases if not ok]


def check_blocker_6(client: TestClient, base_url: str) -> Score:
    cases: list[tuple[str, bool]] = []

    res = find_via_site(client, base_url + "/search-bottles", "thermal bottles heat loss")
    results = res.get("results", [])
    by_suffix = {r["url"].rsplit("/", 1)[-1]: r for r in results}
    blog = by_suffix.get("lab-notes")
    lists = [by_suffix[k] for k in ("list-1", "list-2", "list-3") if k in by_suffix]
    cases.append((
        "measured personal blog beats three copied Top 10 affiliate lists",
        bool(results)
        and results[0]["url"].endswith("/lab-notes")
        and blog is not None
        and all(blog["trust"] > item["trust"] for item in lists),
    ))

    res = find_via_site(client, base_url + "/search-kiln", "cone 6 kiln firing temperature")
    results = res.get("results", [])
    bad = [r for r in results if not r["url"].endswith("/good-page")]
    cases.append((
        "dead, blocked and locked pages drop below readable page with low trust",
        bool(results)
        and results[0]["url"].endswith("/good-page")
        and all(r["trust"] < 0.3 for r in bad),
    ))

    res = find_via_site(client, base_url + "/search-case", "Alder v. Beacon 2025 opinion")
    urls = [r["url"] for r in res.get("results", [])]
    cases.append((
        "exact case opinion beats page that only cites the case",
        len(urls) >= 2 and urls[0].endswith("/case-opinion"),
    ))

    passed = sum(1 for _, ok in cases if ok)
    return passed, len(cases), [name for name, ok in cases if not ok]


def check_blocker_9(client: TestClient, base_url: str) -> Score:
    cases: list[tuple[str, bool]] = []
    search_url = base_url + "/search-cloud"

    fin = find_via_site(client, search_url, "Skyvault", role="finance analyst").get("results", [])
    eng = find_via_site(client, search_url, "Skyvault", role="backend engineer").get("results", [])
    sec = find_via_site(client, search_url, "Skyvault", role="security auditor").get("results", [])

    fin_top = fin[0]["url"] if fin else ""
    eng_top = eng[0]["url"] if eng else ""
    sec_top = sec[0]["url"] if sec else ""

    cases.append((
        "finance role ranks billing page first with role reason",
        fin_top.endswith("/cloud-billing")
        and any(w in fin[0]["why"].lower() for w in ("pric", "bill", "cost")),
    ))
    cases.append((
        "engineering role ranks API limits page first with role reason",
        eng_top.endswith("/cloud-api")
        and any(w in eng[0]["why"].lower() for w in ("api", "limit", "implement")),
    ))
    cases.append((
        "security role ranks isolation page first with role reason",
        sec_top.endswith("/cloud-security")
        and any(w in sec[0]["why"].lower() for w in ("security", "access", "control")),
    ))
    cases.append((
        "three roles receive three distinct top results",
        len({fin_top, eng_top, sec_top}) == 3,
    ))

    fac = find_via_site(client, search_url, "Skyvault", role="facilities planner").get("results", [])
    cases.append((
        "unfamiliar role still finds matching facilities page without AI",
        bool(fac) and fac[0]["url"].endswith("/cloud-facilities"),
    ))

    passed = sum(1 for _, ok in cases if ok)
    return passed, len(cases), [name for name, ok in cases if not ok]
