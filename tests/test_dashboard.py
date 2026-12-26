"""Local dashboard routes, with no provider requests."""

from urllib.parse import urlsplit

import pytest
from playwright.sync_api import expect, sync_playwright

from conftest import Site
from engine.extract import count_tokens


# --- local assets ---


def test_dashboard_assets(call):
    home = call.http.get("/dashboard")
    assert home.status_code == 200
    assert "Search for evidence" in home.text
    assert "default-src 'self'" in home.headers["content-security-policy"]
    for filename in ("app.js", "ui.css", "mono-500.woff2", "mono-700.woff2", "OFL.txt"):
        response = call.http.get("/dashboard/" + filename)
        assert response.status_code == 200 and response.content
    assert call.http.get("/dashboard/__init__.py").status_code == 404


# --- token comparison ---


def test_dashboard_count_excludes_page_text_from_response(call, site):
    response = call.http.post("/dashboard/tokens", json={"url": site.url + "/plain"})
    assert response.status_code == 200
    assert set(response.json()) == {"tokens"}
    assert response.json()["tokens"] >= count_tokens("First para.")


def test_no_savings_for_incomplete_page(call, site):
    response = call.http.post("/dashboard/tokens", json={"url": site.url + "/empty"})
    assert response.json() == {"tokens": None}


def test_dashboard_cannot_read_local_services(call):
    response = call.http.post("/dashboard/tokens", json={"url": "http://127.0.0.1:1/"})
    assert response.status_code == 403


# --- local browser ---


@pytest.fixture
def dashboard(call):
    def serve(route):
        request = route.request
        path = urlsplit(request.url).path
        response = call.http.request(request.method, path, content=request.post_data,
                                     headers={"content-type": "application/json"})
        route.fulfill(status=response.status_code, body=response.content,
                      content_type=response.headers["content-type"])

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page.route("**/*", serve)
        page.goto("http://dashboard.test/dashboard")
        yield page
        browser.close()


def test_dashboard_narrow_menu(dashboard):
    expect(dashboard.get_by_text("CAPS_Lock")).to_be_visible()
    links = dashboard.locator("nav a")
    expect(links).to_have_count(7)
    for width in (320, 501, 800, 820):
        dashboard.set_viewport_size({"width": width, "height": 740})
        assert links.evaluate_all("""links => links.every(link =>
            link.getBoundingClientRect().right <= innerWidth && link.scrollWidth <= link.clientWidth
        )""")


def test_dashboard_tokens_and_plain_text(dashboard, site, monkeypatch):
    text = "&lt;img src=x&gt; A sample paragraph for the local reader."
    monkeypatch.setattr(Site, "do_GET", lambda handler: handler.reply(f"<main><p>{text}</p></main>"))
    dashboard.locator('nav a[href="#inspect"]').click()
    form = dashboard.locator("#inspect form")
    form.get_by_label("Page URL").fill(site.url + "/sample")
    form.get_by_role("button", name="Inspect page").click()
    expect(dashboard.locator("pre")).to_contain_text("<img src=x>")
    expect(dashboard.locator("#output img")).to_have_count(0)
    comparison = dashboard.get_by_role("region", name="Token comparison")
    expect(comparison.locator("small")).to_have_text(["Full page tokens", "Our tokens"])
    assert comparison.bounding_box()["y"] < dashboard.locator("pre").bounding_box()["y"]


def test_dashboard_copycat(dashboard, site, monkeypatch):
    def serve(handler):
        text = " ".join(f"term{i}" for i in range(60))
        handler.reply("<p>Short</p>" if handler.path == "/short" else f"<main><p>{text}</p></main>")

    monkeypatch.setattr(Site, "do_GET", serve)
    dashboard.locator('nav a[href="#copycat"]').click()
    urls = [site.url + path for path in ("/one", "/two", "/short")]
    field = dashboard.get_by_label("Public URLs")
    submit = dashboard.get_by_role("button", name="Compare pages")
    field.fill("\n".join([urls[0], urls[0]]))
    submit.click()
    expect(dashboard.get_by_role("status")).to_contain_text("2 to 12")
    field.fill("\n".join(urls))
    submit.click()
    expect(dashboard.get_by_role("status")).to_contain_text("2 pages compared · 1 distinct source")
    expect(dashboard.locator("#output p")).to_have_text(urls)
    expect(dashboard.locator("#output h2")).to_have_text(["Source 1 · Shared wording", "Not compared"])


# --- time machine ---


def test_dashboard_timeline(dashboard, site, monkeypatch):
    def serve(handler):
        handler.reply("<main><p>The storage rule is effective from 2024-01-01.</p>"
                      "<p>The storage rule was amended on 2025-01-01.</p></main>")

    monkeypatch.setattr(Site, "do_GET", serve)
    dashboard.locator('nav a[href="#timeline"]').click()
    form = dashboard.locator("#timeline form")
    form.get_by_label("Page URL").fill(site.url + "/rules")
    form.get_by_label("Date", exact=True).fill("2024-06-01")
    form.get_by_label("Question", exact=True).fill("storage")
    form.get_by_role("button", name="Check date").click()
    expect(dashboard.locator("#output h2")).to_have_text(["Rule on selected date", "active", "Dated timeline"])
    expect(dashboard.locator("#output .detail pre")).to_have_text("The storage rule is effective from 2024-01-01.")
    expect(dashboard.locator(".timeline-step")).to_have_count(2)
