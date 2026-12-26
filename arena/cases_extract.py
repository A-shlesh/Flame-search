"""Arena cases for Owner 1: Blocker 1 (whole page comes back) and Blocker 7 (charts and tables)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from .site import (
    Score,
    build_pdf,
    est_tokens,
    find_via_site,
    inspect_page,
    open_all_text,
    open_slice,
    pdf_grid,
    pdf_text,
    reply_bytes,
    reply_html,
    reply_json,
    reply_text,
)

# --- Blocker 1 pages ---

_FILLER = (
    "Routine harbor upkeep includes inspecting mooring bollards, clearing kelp from slipways, "
    "checking navigation buoy batteries, repainting dock ladders, and logging tide levels. "
)


def _harbor_manual_html() -> str:
    sections = []
    for i in range(1, 51):
        if i == 33:
            body = (
                "<p>Dry dock bay 4 holds vessels up to 38 meters long and requires booking "
                "72 hours ahead through the dockmaster desk.</p>"
                f"<p>{_FILLER * 8}</p>"
            )
            title = "Dry Dock Bay Specifications"
        else:
            body = f"<p>Section {i} covers general pier operations. {_FILLER * 18}</p>"
            title = f"Pier Operations Log {i}"
        sections.append(f"<section><h2>{title}</h2>{body}</section>")
    return (
        "<html><head><title>Northport Harbor Operations Manual</title></head><body>"
        '<a href="#main">Skip to content</a>'
        "<nav><a href='/p1'>Schedules</a><a href='/p2'>Tides</a><a href='/p3'>Contact</a></nav>"
        "<div class='cookie-banner'>We use cookies to improve your browsing experience. Accept all.</div>"
        f"<main id='main'><h1>Northport Harbor Operations Manual</h1>{''.join(sections)}</main>"
        "<footer>Copyright Northport Port Authority. Privacy policy. Terms of use.</footer>"
        "</body></html>"
    )


def _ordinance_text() -> str:
    lines = ["Municipal Marina Ordinance\n"]
    for sec in range(1, 16):
        lines.append(f"Section {sec}. Marina Rule Group {sec}\n")
        for para in range(1, 4):
            if sec == 14 and para == 2:
                lines.append(
                    f"{sec}.{para} Quiet mooring hours run from 22:30 to 06:00 and generator use "
                    "is prohibited outside emergency bilge pumping.\n"
                )
            else:
                lines.append(f"{sec}.{para} General slip conduct applies. {_FILLER * 4}\n")
    return "\n".join(lines)


# --- Blocker 7 pages ---

_BAKERY_TABLE = (
    "<html><head><title>Millstone Bakery Wholesale Sheet</title></head><body>"
    "<h1>Millstone Bakery Wholesale Sheet</h1>"
    "<p>Current wholesale prices for café accounts.</p>"
    "<table><caption>Loaf Case Pricing</caption>"
    "<thead><tr><th>Variety</th><th>Unit Weight</th><th>Case Price</th><th>Lead Time</th></tr></thead>"
    "<tbody>"
    "<tr><td>Sourdough</td><td>800 g</td><td>$36.00</td><td>24 hours</td></tr>"
    "<tr><td>Brioche</td><td>650 g</td><td>$42.50</td><td>48 hours</td></tr>"
    "<tr><td>Focaccia</td><td>900 g</td><td>$39.75</td><td>24 hours</td></tr>"
    "</tbody></table></body></html>"
)

_CLINIC_MERGED_TABLE = (
    "<html><head><title>Cedar Clinic Room Schedule</title></head><body>"
    "<h1>Cedar Clinic Room Schedule</h1>"
    "<table>"
    "<thead>"
    "<tr><th rowspan='2'>Wing</th><th rowspan='2'>Shift</th><th colspan='2'>Coverage</th></tr>"
    "<tr><th>Room</th><th>Co-pay</th></tr>"
    "</thead>"
    "<tbody>"
    "<tr><td rowspan='2'>East Wing</td><td>Morning</td><td>Room 101</td><td>$45</td></tr>"
    "<tr><td>Afternoon</td><td>Room 204</td><td>$65</td></tr>"
    "<tr><td>West Wing</td><td>Morning</td><td>Room 302</td><td>$50</td></tr>"
    "</tbody></table></body></html>"
)

_SVG_CHART = (
    "<html><head><title>Rainwater Harvesting Output</title></head><body>"
    "<h1>Rainwater Harvesting Output</h1>"
    "<figure>"
    "<svg width='400' height='220' role='img' aria-label='Quarterly rainwater output in liters'>"
    "<title>Quarterly Rainwater Output (Liters)</title>"
    "<rect x='40' y='120' width='50' height='60'/>"
    "<text x='65' y='198'>Q1</text><text x='65' y='112'>120</text>"
    "<rect x='120' y='90' width='50' height='90'/>"
    "<text x='145' y='198'>Q2</text><text x='145' y='82'>185</text>"
    "<rect x='200' y='60' width='50' height='120'/>"
    "<text x='225' y='198'>Q3</text><text x='225' y='52'>240</text>"
    "<rect x='280' y='25' width='50' height='155'/>"
    "<text x='305' y='198'>Q4</text><text x='305' y='18'>310</text>"
    "</svg>"
    "<figcaption>Measured liters collected from the north roof tank in 2026.</figcaption>"
    "</figure></body></html>"
)


def _two_col_pdf() -> bytes:
    left = [
        pdf_text(40, 60, "Solar Lantern Assembly", size=13, bold=True),
        pdf_text(40, 86, "Step 1 clean the glass dome before mounting"),
        pdf_text(40, 102, "Step 2 align the brass ring with both notches"),
        pdf_text(40, 118, "Step 3 torque fasteners evenly to 4.2 Nm total"),
        pdf_text(40, 134, "Step 4 press the silicone gasket into the rim"),
        pdf_text(40, 150, "Step 5 seat the upper cap until the latch clicks"),
        pdf_text(40, 166, "Step 6 test the dusk sensor in a shaded room"),
    ]
    right = [
        pdf_text(330, 60, "Battery Storage Guide", size=13, bold=True),
        pdf_text(330, 86, "Keep spare lithium packs dry during transit"),
        pdf_text(330, 102, "Store idle cells at 15 C in a ventilated locker"),
        pdf_text(330, 118, "Avoid direct midday sunlight on sealed cases"),
        pdf_text(330, 134, "Check terminal voltage once every three months"),
        pdf_text(330, 150, "Top up depleted units before winter deployment"),
        pdf_text(330, 166, "Recycle swollen packs at an approved depot"),
    ]
    return build_pdf([left + right], title="Field Lantern Manual")


def _table_pdf() -> bytes:
    marks = [
        pdf_text(40, 50, "Quarry Supply Costs", size=13, bold=True),
        *pdf_grid(
            40,
            80,
            [
                ["Material", "Qty", "Unit Cost"],
                ["Timber", "12", "$94"],
                ["Granite", "8", "$188"],
                ["Copper", "5", "$310"],
            ],
        ),
    ]
    return build_pdf([marks], title="Quarry Supply Costs")


# --- route handler ---

HARBOR_HTML = _harbor_manual_html()
ORDINANCE_TEXT = _ordinance_text()
TWO_COL_PDF = _two_col_pdf()
TABLE_PDF = _table_pdf()


def make_handler(base_url_fn):
    def handle(handler):
        path = handler.path.split("?")[0]
        if path == "/search":
            base = base_url_fn()
            return reply_json({
                "results": [
                    {
                        "url": base + "/manual",
                        "title": "Northport Harbor Operations Manual",
                        "snippet": "Dock specifications, dry dock bay 4 booking rules, and pier logs.",
                    },
                    {
                        "url": base + "/ordinance",
                        "title": "Municipal Marina Ordinance",
                        "snippet": "Numbered sections covering slip conduct and quiet mooring hours.",
                    },
                ]
            })
        if path == "/manual":
            return reply_html(HARBOR_HTML)
        if path == "/ordinance":
            return reply_text(ORDINANCE_TEXT)
        if path == "/bakery":
            return reply_html(_BAKERY_TABLE)
        if path == "/clinic":
            return reply_html(_CLINIC_MERGED_TABLE)
        if path == "/rainwater":
            return reply_html(_SVG_CHART)
        if path == "/lantern.pdf":
            return reply_bytes(TWO_COL_PDF, "application/pdf")
        if path == "/quarry.pdf":
            return reply_bytes(TABLE_PDF, "application/pdf")
        return None

    return handle


# --- checks ---


def check_blocker_1(client: TestClient, base_url: str) -> Score:
    cases: list[tuple[str, bool]] = []

    manual_url = base_url + "/manual"
    full_tokens = est_tokens(HARBOR_HTML)
    inspected, inspect_raw = inspect_page(client, manual_url, "dry dock bay 4 booking hours")
    top_id = inspected["outline"][0]["slice_id"]
    opened, open_raw = open_slice(client, manual_url, top_id)
    used_tokens = est_tokens(inspect_raw) + est_tokens(open_raw)
    content = opened.get("content", "")
    savings = (full_tokens - used_tokens) / full_tokens
    cases.append((
        f"40k-token manual returns exact answer with >=70% fewer tokens (saved {savings:.0%})",
        full_tokens >= 35_000
        and "38 meters" in content
        and "72 hours ahead" in content
        and savings >= 0.70,
    ))
    cases.append((
        "clutter removed from opened slice",
        "Skip to content" not in content
        and "Accept all" not in content
        and "Copyright Northport Port Authority" not in content,
    ))

    found = find_via_site(client, base_url + "/search", "dry dock bay 4")
    first_url = found["results"][0]["url"] if found.get("results") else ""
    cases.append((
        "/find reaches the harbor manual first",
        first_url == manual_url,
    ))

    ord_url = base_url + "/ordinance"
    ord_full = est_tokens(ORDINANCE_TEXT)
    ord_inspected, ord_i_raw = inspect_page(client, ord_url, "quiet mooring hours generator")
    ord_open, ord_o_raw = open_slice(client, ord_url, ord_inspected["outline"][0]["slice_id"])
    ord_content = ord_open.get("content", "")
    ord_used = est_tokens(ord_i_raw) + est_tokens(ord_o_raw)
    cases.append((
        "numbered plain-text ordinance splits and answers cheaply",
        len(ord_inspected.get("outline", [])) >= 1
        and "22:30 to 06:00" in ord_content
        and ord_used < ord_full * 0.50,
    ))

    passed = sum(1 for _, ok in cases if ok)
    return passed, len(cases), [name for name, ok in cases if not ok]


def check_blocker_7(client: TestClient, base_url: str) -> Score:
    cases: list[tuple[str, bool]] = []

    text, _, _ = open_all_text(client, base_url + "/bakery", "Brioche case price")
    brioche_row = next((ln for ln in text.splitlines() if "Brioche" in ln), "")
    cases.append((
        "HTML price table pairs Brioche with $42.50 and headers",
        "Case Price" in text and "$42.50" in brioche_row and "48 hours" in brioche_row,
    ))

    text, _, _ = open_all_text(client, base_url + "/clinic", "East Wing Afternoon co-pay")
    afternoon_row = next((ln for ln in text.splitlines() if "Afternoon" in ln), "")
    cases.append((
        "merged-cell table keeps East Wing with Afternoon Room 204 $65",
        "East Wing" in afternoon_row and "Room 204" in afternoon_row and "$65" in afternoon_row,
    ))

    text, _, _ = open_all_text(client, base_url + "/lantern.pdf", "torque fasteners", max_slices=4)
    left_ok = (
        "Step 1 clean the glass dome before mounting" in text
        and "Step 3 torque fasteners evenly to 4.2 Nm total" in text
        and "Store idle cells at 15 C in a ventilated locker" in text
    )
    order_ok = (
        left_ok
        and text.index("Step 1 clean the glass dome before mounting")
        < text.index("Step 3 torque fasteners evenly to 4.2 Nm total")
        < text.index("Step 6 test the dusk sensor in a shaded room")
        < text.index("Store idle cells at 15 C in a ventilated locker")
    )
    cases.append((
        "two-column PDF reads left column before right column",
        order_ok,
    ))

    text, _, _ = open_all_text(client, base_url + "/quarry.pdf", "Granite unit cost", max_slices=4)
    granite_row = next((ln for ln in text.splitlines() if "Granite" in ln), "")
    cases.append((
        "PDF grid table keeps Granite paired with $188",
        "Unit Cost" in text and "$188" in granite_row,
    ))

    text, _, _ = open_all_text(client, base_url + "/rainwater", "Q3 rainwater output", max_slices=4)
    cases.append((
        "SVG chart exposes exact Q3 value 240",
        "Q3" in text and "240" in text and "Quarterly Rainwater Output" in text,
    ))

    passed = sum(1 for _, ok in cases if ok)
    return passed, len(cases), [name for name, ok in cases if not ok]
