"""Compare a public page with a saved, cleaned snapshot on demand."""

import asyncio
import secrets
import time
from collections import OrderedDict

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from .fetch import check_url, fresh_read
from .models import EngineError

router = APIRouter()
MAX_WATCHES = 32
MAX_BYTES = 1_000_000
TTL = 3600


# --- snapshots ---


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(min_length=1, max_length=8192)


async def snapshot(request, url):
    try:
        async with asyncio.timeout(18):
            with fresh_read():
                doc, warnings = await request.app.state.load(url, None)
    except TimeoutError:
        raise EngineError("internal", "The watch timed out.") from None
    codes = {w.code for w in warnings}
    if doc.status == 401 or "login_required" in codes:
        raise EngineError("blocked", "The watched page requires a login.")
    if doc.status in (404, 410) or "not_found" in codes:
        raise EngineError("not_found", "The watched page was not found.")
    if doc.truncated or not doc.complete or not doc.slices or "partial" in codes:
        raise EngineError("blocked", "The page is incomplete. Try checking again later.")
    parts = {}
    size = 0
    for part in doc.slices:
        text = part.content
        size += len(text.encode()) + len(part.slice_id)
        if size > MAX_BYTES:
            raise EngineError("unsupported", "The page is too large to watch.")
        parts[part.slice_id] = text
    return parts


def changes(before, after):
    result = []
    for key in dict.fromkeys([*before, *after]):
        old, new = before.get(key), after.get(key)
        if old == new:
            continue
        kind = "added" if old is None else "removed" if new is None else "changed"
        result.append({"slice_id": key, "change": kind, "before": old, "after": new})
    return result


# --- in-memory watches ---


def watches(request):
    state = request.app.state
    if not hasattr(state, "watches"):
        state.watches = OrderedDict()
    saved = state.watches
    while saved and next(iter(saved.values()))[0] <= time.monotonic():
        saved.popitem(last=False)
    return saved


@router.post("/watch")
async def save(target: Target, request: Request):
    url = check_url(target.url)
    parts = await snapshot(request, url)
    key = secrets.token_urlsafe(24)
    saved = watches(request)
    if len(saved) >= MAX_WATCHES:
        saved.popitem(last=False)
    saved[key] = (time.monotonic() + TTL, url, parts)
    return {"watch_id": key, "slices": len(parts), "expires_in": TTL}


@router.post("/watch/{watch_id}/check")
async def check(watch_id: str, request: Request):
    item = watches(request).get(watch_id)
    if item is None:
        raise EngineError("not_found", "Unknown or expired watch.")
    _, url, before = item
    after = await snapshot(request, url)
    return {"watch_id": watch_id, "changes": changes(before, after)}
