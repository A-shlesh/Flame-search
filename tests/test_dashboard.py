"""Local dashboard routes, with no provider requests."""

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
