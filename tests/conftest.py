"""A local site on 127.0.0.1 serves every fixture, so tests need no internet."""

import os
import gzip
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from engine.config import Settings
from engine.fetch import Fetcher
from engine.models import CONTRACT, Hit
from engine.server import create_app

# --- tests never use the real keys in .env ---

for _name in ("TAVILY_API_KEY", "YOU_API_KEY", *(f"GEMINI_API_KEY_{n}" for n in range(1, 5))):
    os.environ[_name] = ""

PAGES = Path(__file__).parent / "pages"
WORDS = "The quick brown fox crosses the wide river before noon. "


class Site(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, body, status=200, content_type="text/html; charset=utf-8", **headers):
        body = body if isinstance(body, bytes) else body.encode()
        self.send_response(status)
        if content_type:
            self.send_header("Content-Type", content_type)
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        self.server.requests.append((path, query, self.headers.get("Cookie")))
        port = self.server.server_port
        if path.endswith(".html") and (PAGES / path[1:]).exists():
            self.reply((PAGES / path[1:]).read_bytes())
        elif path == "/cookie":
            self.reply(f"<p>cookie={self.headers.get('Cookie')}</p>", Set_Cookie="s=leak")
        elif path == "/hop":
            self.reply("", 302, Location="/ferry.html")
        elif path == "/loop":
            self.reply("", 302, Location="/loop")
        elif path == "/to-private":
            self.reply("", 302, Location="http://10.0.0.1/")
        elif path == "/to-local":
            self.reply("", 302, Location=f"http://localhost:{port}/ferry.html")
        elif path == "/to-file":
            self.reply("", 302, Location="file:///etc/passwd")
        elif path == "/to-other-host":
            self.reply("", 302, Location=f"http://127.0.0.2:{port}/cookie")
        elif path == "/latin":
            self.reply("<p>caf\xe9 \x93quoted\x94</p>".encode("latin-1"), content_type="text/html")
        elif path == "/sjis":
            page = '<meta charset="shift_jis"><p>日本語</p>'
            self.reply(page.encode("shift_jis"), content_type="text/html")
        elif path == "/bad-charset":
            self.reply("<p>fine</p>", content_type="text/html; charset=nonsense")
        elif path == "/gzip":
            self.reply(gzip.compress(b"<p>unpacked</p>"), Content_Encoding="gzip")
        elif path == "/bad-gzip":
            self.reply(b"not gzip", Content_Encoding="gzip")
        elif path == "/slow":
            time.sleep(1.5)
            self.reply("late")
        elif path == "/drip":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            try:
                self.wfile.write(b"<h1>Drip</h1><p>First words arrived.</p>")
                self.wfile.flush()
                time.sleep(1.5)
            except OSError:
                pass
        elif path == "/many":
            body = "".join(f"<h2>{'Näme ' * 30}{i}</h2><p>text {i}</p>" for i in range(900))
            self.reply(body)
        elif path == "/parts":
            topics = "".join(f"<h3>Topic {i}</h3><p>{f'About topic {i}. ' * 30}</p>" for i in range(20))
            parts = "".join(f"<h2>Part {i}</h2><p>Part intro.</p>{topics}" for i in range(6))
            self.reply(f"<h1>Guide</h1>{parts}<h3>Lantern</h3><p>{'A lantern hangs on every mooring post of the pier. ' * 8}</p>")
        elif path == "/long":
            self.reply(f"<h1>Long</h1><p>{WORDS * 20000}</p><pre>{'x' * 300000}</pre>")
        elif path == "/deep":
            self.reply("<div>" * 20000 + "deep text" + "</div>" * 20000)
        elif path == "/pdf":
            self.reply(b"%PDF-1.7", content_type="application/pdf")
        elif path.endswith(".pdf"):
            self.reply((PAGES / path[1:]).read_bytes(), content_type="application/pdf")
        elif path == "/empty":
            self.reply(b"", content_type=None)
        elif path == "/plain":
            self.reply("First para.\n\nSecond <b>para</b>.", content_type="text/plain")
        elif path == "/results.json":
            items = [{"title": "A ferry", "url": "/ferry.html", "date": "2026-01-05"}, 3, {}]
            self.reply(json.dumps({"results": items}), content_type="application/json")
        elif path.startswith("/status/"):
            self.reply("<h1>Oops</h1><p>Error page.</p>", int(path.rsplit("/", 1)[1]))
        else:
            self.reply("<h1>Missing</h1>", 404)


class SiteServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        """Stay quiet when a client hangs up: printing while Python exits would abort it."""
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


@pytest.fixture
def site():
    server = SiteServer(("127.0.0.1", 0), Site)
    server.requests = []
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}).start()
    port = server.server_port
    yield SimpleNamespace(url=f"http://127.0.0.1:{port}", port=port, requests=server.requests)
    server.shutdown()
    server.server_close()


class FakeProvider:
    def __init__(self, hits=(), error=None):
        self.hits, self.error, self.calls = list(hits), error, []

    async def search(self, *args):
        self.calls.append(args)
        if self.error:
            raise self.error
        return self.hits

    async def aclose(self):
        pass


@pytest.fixture
def make_client(site):
    """Start an engine that may reach the fixture site and no other local address."""
    open_clients = []

    def make(provider=None, budget=18.0, **fetch_options):
        allowed = frozenset({("127.0.0.1", site.port)})
        fetcher = Fetcher(test_allow=allowed, **fetch_options)
        provider = provider or FakeProvider([Hit(site.url + "/ferry.html", "Harbour ferry")])
        app = create_app(Settings(time_budget_s=budget), fetcher, provider)
        client = TestClient(app, raise_server_exceptions=False)
        client.__enter__()
        open_clients.append(client)

        def call(path, **fields):
            return client.post(path, json={"contract": CONTRACT, **fields})

        call.http = client
        return call

    yield make
    for client in open_clients:
        client.__exit__(None, None, None)


@pytest.fixture
def make_app(site):
    """An engine that may reach the fixture site, whose web search gives these hits or fails."""
    def make(hits):
        fetcher = Fetcher(test_allow=frozenset({("127.0.0.1", site.port)}))
        failed = isinstance(hits, Exception)
        return create_app(Settings(), fetcher, FakeProvider(() if failed else hits, hits if failed else None))
    return make


@pytest.fixture
def call(make_client):
    return make_client()
