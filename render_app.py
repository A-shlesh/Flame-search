"""Public demo entry point. Local and benchmark servers use engine.server directly."""

from collections import deque
from time import monotonic

from fastapi import Request
from fastapi.responses import JSONResponse, RedirectResponse

from engine.server import MAX_REQUEST_BYTES, create_app

app = create_app()


@app.get("/")
async def home():
    return RedirectResponse("/dashboard")


# A single worker shares the demo budget across all visitors.
requests = deque()
searches = deque()


def allowed(times, limit):
    now = monotonic()
    while times and times[0] <= now - 60:
        times.popleft()
    if len(times) >= limit:
        return False
    times.append(now)
    return True


def error(status, message):
    return JSONResponse({"error": {"code": "blocked", "message": message}}, status_code=status)


@app.middleware("http")
async def public_demo(request: Request, call_next):
    if request.method != "POST":
        return await call_next(request)
    if not allowed(requests, 90):
        return error(429, "The demo is busy. Try again in a minute.")
    if request.url.path.rstrip("/") in ("/find", "/search") and not allowed(searches, 10):
        return error(429, "The demo search limit was reached. Try again in a minute.")

    # The dashboard sends small JSON bodies and never needs private credentials.
    size = request.headers.get("content-length", "")
    if not size.isdecimal() or len(size) > 9 or int(size) > MAX_REQUEST_BYTES:
        return error(413, "Send a small request with a content length.")
    if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
        return error(415, "Use application/json.")
    try:
        body = await request.json()
    except (ValueError, RecursionError):
        return error(400, "Invalid JSON.")
    if not isinstance(body, dict) or "account" in body or "source" in body:
        return error(400, "This demo only supports public pages and standard search.")
    return await call_next(request)
