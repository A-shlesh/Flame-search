"""Shared helpers for serving local arena sites and calling the engine API."""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from fastapi.testclient import TestClient

from engine.config import Settings
from engine.fetch import Fetcher
from engine.models import CONTRACT

RouteReply = tuple[int, str, bytes, dict[str, str]]
HandlerFn = Callable[[BaseHTTPRequestHandler], RouteReply | None]
Score = tuple[int, int, list[str]]

# --- HTTP helpers ---


def reply_html(body: str, status: int = 200, **headers: str) -> RouteReply:
    return status, "text/html; charset=utf-8", body.encode("utf-8"), headers


def reply_text(body: str, status: int = 200, **headers: str) -> RouteReply:
    return status, "text/plain; charset=utf-8", body.encode("utf-8"), headers


def reply_json(data: Any, status: int = 200, **headers: str) -> RouteReply:
    raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
    return status, "application/json; charset=utf-8", raw, headers


def reply_bytes(
    data: bytes, content_type: str, status: int = 200, **headers: str
) -> RouteReply:
    return status, content_type, data, headers


class _QuietServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


class LocalSite:
    """One loopback HTTP server backing one or more arena stories."""

    def __init__(self, handler: HandlerFn):
        self._handler = handler
        self.requests: list[tuple[str, str]] = []
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _send(self, result: RouteReply | None) -> None:
                if result is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                status, ctype, data, headers = result
                self.send_response(status)
                if ctype:
                    self.send_header("Content-Type", ctype)
                for key, value in headers.items():
                    self.send_header(key.replace("_", "-"), value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                outer.requests.append(("GET", self.path))
                self._send(outer._handler(self))

            def do_POST(self):
                outer.requests.append(("POST", self.path))
                self._send(outer._handler(self))

        self._server = _QuietServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_port
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


# --- engine client helpers ---


def offline_settings() -> Settings:
    """Settings with no search key and no AI key."""
    return Settings(
        tavily_api_key="",
        gemini_api_keys=(),
        gemini_models=(),
        elevenlabs_api_key="",
    )


def make_fetcher(
    ports: list[int], *, renderer=None, authenticator=None, timeout_s: float = 12.0
) -> Fetcher:
    allow = frozenset(("127.0.0.1", port) for port in ports)
    return Fetcher(
        renderer=renderer,
        authenticator=authenticator,
        timeout_s=timeout_s,
        test_allow=allow,
    )


def est_tokens(text_or_bytes: str | bytes) -> int:
    raw = text_or_bytes if isinstance(text_or_bytes, bytes) else text_or_bytes.encode("utf-8")
    return (len(raw) + 3) // 4


def find_via_site(
    client: TestClient,
    search_url: str,
    query: str,
    role: str | None = None,
    max_age_days: int | None = None,
    account: dict[str, str] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "contract": CONTRACT,
        "query": query,
        "role": role,
        "freshness": {"max_age_days": max_age_days} if max_age_days else None,
        "source": {"search_url": search_url},
    }
    if account is not None:
        body["account"] = account
    return client.post("/find", json=body).json()


def inspect_page(
    client: TestClient,
    url: str,
    query: str = "details",
    account: dict[str, str] | None = None,
) -> tuple[dict[str, Any], bytes]:
    body: dict[str, Any] = {"contract": CONTRACT, "url": url, "query": query}
    if account is not None:
        body["account"] = account
    resp = client.post("/inspect", json=body)
    return resp.json(), resp.content


def open_slice(
    client: TestClient,
    url: str,
    slice_id: str,
    account: dict[str, str] | None = None,
) -> tuple[dict[str, Any], bytes]:
    body: dict[str, Any] = {"contract": CONTRACT, "url": url, "slice_id": slice_id}
    if account is not None:
        body["account"] = account
    resp = client.post("/open", json=body)
    return resp.json(), resp.content


def open_first(
    client: TestClient,
    url: str,
    query: str = "details",
    account: dict[str, str] | None = None,
) -> tuple[str, list[dict]]:
    inspected, _ = inspect_page(client, url, query, account=account)
    slice_id = inspected["outline"][0]["slice_id"]
    opened, _ = open_slice(client, url, slice_id, account=account)
    return opened["content"], opened["warnings"]


def open_all_text(
    client: TestClient,
    url: str,
    query: str = "details",
    account: dict[str, str] | None = None,
    max_slices: int = 12,
) -> tuple[str, list[dict], int]:
    inspected, inspect_raw = inspect_page(client, url, query, account=account)
    warnings = list(inspected.get("warnings", []))
    parts: list[str] = []
    used = est_tokens(inspect_raw)
    for row in inspected.get("outline", [])[:max_slices]:
        opened, raw = open_slice(client, url, row["slice_id"], account=account)
        parts.append(opened.get("content", ""))
        warnings.extend(opened.get("warnings", []))
        used += est_tokens(raw)
    return "\n\n".join(parts), warnings, used


# --- minimal PDF builder ---

_PDF_HEIGHT = 792


def pdf_text(x: int, y: int, words: str, size: int = 10, bold: bool = False) -> str:
    safe = words.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
    font = "F2" if bold else "F1"
    return f"BT /{font} {size} Tf 0 0 0 rg {x} {_PDF_HEIGHT - y} Td ({safe}) Tj ET"


def pdf_grid(x: int, y: int, rows: list[list[str]], col_w: int = 100, row_h: int = 20) -> list[str]:
    right = x + col_w * len(rows[0])
    bottom = y + row_h * len(rows)
    marks = [
        f"0.5 w {x} {_PDF_HEIGHT - (y + i * row_h)} m {right} {_PDF_HEIGHT - (y + i * row_h)} l S"
        for i in range(len(rows) + 1)
    ]
    marks += [
        f"0.5 w {x + j * col_w} {_PDF_HEIGHT - y} m {x + j * col_w} {_PDF_HEIGHT - bottom} l S"
        for j in range(len(rows[0]) + 1)
    ]
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            if cell:
                marks.append(pdf_text(x + 4 + j * col_w, y + 14 + i * row_h, cell))
    return marks


def build_pdf(pages: list[list[str]], title: str = "") -> bytes:
    """Assemble a tiny valid PDF with Helvetica and Helvetica-Bold."""
    count = len(pages)
    kids = " ".join(f"{5 + 2 * i} 0 R" for i in range(count))
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    ]
    for marks in pages:
        content = "\n".join(marks)
        size = len(content.encode("cp1252"))
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 {_PDF_HEIGHT}]"
            " /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >>"
            f" /Contents {6 + 2 * ((len(objs) - 4) // 2)} 0 R >>"
        )
        objs.append(f"<< /Length {size} >>\nstream\n{content}\nendstream")
    objs.append(f"<< /Title ({title}) /CreationDate (D:20260201090000Z) >>")
    trailer = f"/Size {len(objs) + 1} /Root 1 0 R /Info {len(objs)} 0 R"
    data = bytearray(b"%PDF-1.7\n")
    offsets = []
    for num, item in enumerate(objs, 1):
        offsets.append(len(data))
        data += f"{num} 0 obj\n{item}\nendobj\n".encode("cp1252")
    xref = "".join(f"{pos:010} 00000 n \n" for pos in offsets)
    tail = (
        f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n{xref}"
        f"trailer\n<< {trailer} >>\nstartxref\n{len(data)}\n%%EOF"
    )
    return bytes(data) + tail.encode("cp1252")
