"""Local dashboard assets and full-page token estimate."""

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ..extract import count_tokens
from ..models import EngineError

router = APIRouter()
ROOT = Path(__file__).parent
ASSETS = {"app.js", "ui.css", "mono-500.woff2", "mono-700.woff2", "OFL.txt"}


# --- local files ---


@router.get("/dashboard")
@router.get("/dashboard/")
async def home():
    return FileResponse(ROOT / "index.html", headers={
        "Content-Security-Policy": "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        "Referrer-Policy": "no-referrer",
    })


@router.get("/dashboard/{name}")
async def asset(name: str):
    if name not in ASSETS:
        raise EngineError("not_found", "Unknown dashboard file.")
    return FileResponse(ROOT / name)


# --- use the same full-page estimate as the local answer tests ---


class Page(BaseModel):
    url: str


@router.post("/dashboard/tokens")
async def tokens(page: Page, request: Request):
    doc, warnings = await request.app.state.load(page.url, None)
    if not doc.complete or doc.truncated or doc.status != 200 or any(
        w.code in {"partial", "login_required", "not_found"} for w in warnings
    ):
        return {"tokens": None}
    text = "\n".join([*(part.text for part in doc.slices), doc.hidden_text])
    return {"tokens": count_tokens(text)}
