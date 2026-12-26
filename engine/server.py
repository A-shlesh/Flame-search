"""The three endpoints: validation, contract errors, time budgets and reply size limits."""

from __future__ import annotations

import asyncio
import json
import logging
import traceback
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.exceptions import HTTPException

from . import rank, safety, search
from .config import Settings
from .extract import count_tokens, extract
from .fetch import Fetcher
from .models import CONTRACT, Account, Document, EngineError, QueryContext, Warning

log = logging.getLogger("engine")

KIB = 1024
FIND_LIMIT = INSPECT_LIMIT = 64 * KIB
OPEN_LIMIT = 256 * KIB
MAX_REQUEST_BYTES = 256 * KIB
MAX_RESULTS, MAX_SLICES, MAX_WARNINGS = 10, 200, 20
STATUS = {"unsupported": 400, "blocked": 403, "not_found": 404, "internal": 500}


# --- requests -------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, hide_input_in_errors=True)


class AccountIn(_Strict):
    username: str = Field("", repr=False)
    password: str = Field("", repr=False)
    login_url: str = Field("", repr=False)
    cookie: str = Field("", repr=False, pattern=r"^[^\r\n\x00]*$")


class _Call(_Strict):
    contract: Literal["agent-search/1"]
    account: AccountIn | None = None

    def login(self) -> Account | None:
        return Account(**self.account.model_dump()) if self.account else None


class Freshness(_Strict):
    max_age_days: Annotated[int, Field(gt=0)]


class Source(_Strict):
    search_url: str


class FindIn(_Call):
    query: str
    role: str | None
    freshness: Freshness | None
    source: Source | None = None


class InspectIn(_Call):
    url: str
    query: str


class OpenIn(_Call):
    url: str
    slice_id: str


# --- replies --------------------------------------------------------------------------


def _encode(payload: dict) -> bytes:
    # "replace" guards against lone surrogates, which UTF-8 can't carry.
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return text.encode("utf-8", "replace")


def _json(body: bytes, status: int = 200) -> Response:
    return Response(body, status, media_type="application/json")


def _error(code: str, message: str) -> Response:
    return _json(_encode({"error": {"code": code, "message": message}}), STATUS[code])


def _fit_list(payload: dict, key: str, limit: int) -> bool:
    """Drop items from the end of payload[key] until the reply fits. True if any went."""
    items = payload[key]
    size = len(_encode({**payload, key: []}))
    for index, item in enumerate(items):
        size += len(_encode(item)) + 1
        if size > limit:
            del items[index:]
            return True
    return False


def _warnings(doc: Document) -> list[dict]:
    return [w.as_dict() for w in safety.check(doc)[:MAX_WARNINGS]]


# --- app ------------------------------------------------------------------------------


def create_app(
    settings: Settings | None = None,
    fetcher: Fetcher | None = None,
    provider: search.WebProvider | None = None,
) -> FastAPI:
    settings = settings or Settings.load()
    fetcher = fetcher or Fetcher(timeout_s=min(12.0, settings.time_budget_s * 2 / 3))
    provider = provider or search.make_provider(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await fetcher.aclose()
        await provider.aclose()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    async def load(url: str, account: Account | None) -> Document:
        page = await fetcher.fetch(url, account)
        if page.status in (403, 429, 451, 503):
            raise EngineError("blocked", f"The site refused the request (HTTP {page.status}).")
        if page.status >= 400 and page.status not in (401, 404, 410):
            raise EngineError("internal", f"The site answered HTTP {page.status}.")
        return await asyncio.to_thread(extract, page)

    async def find(call: FindIn) -> bytes:
        age = call.freshness.max_age_days if call.freshness else None
        if not call.query.strip():
            hits = []
        elif call.source:
            hits = await search.site_search(
                fetcher, call.source.search_url, call.query, call.login()
            )
        else:  # The account is deliberately not passed on.
            hits = await provider.search(call.query, 20, age)
        ranked = rank.rank_hits(hits, QueryContext(call.query, call.role, age))
        payload = {
            "results": [
                {
                    "url": item.hit.url,
                    "title": item.hit.title,
                    "date": item.hit.date,
                    "trust": item.trust,
                    "why": item.why[:300],
                }
                for item in ranked[:MAX_RESULTS]
            ]
        }
        _fit_list(payload, "results", FIND_LIMIT)
        return _encode(payload)

    async def inspect(call: InspectIn) -> bytes:
        doc = await load(call.url, call.login())
        ranked = await asyncio.to_thread(rank.rank_slices, doc.slices, call.query)
        payload = {
            "outline": [
                {
                    "slice_id": item.slice_id,
                    "kind": item.kind,
                    "title": item.title,
                    "tokens": count_tokens(item.content),
                }
                for item in ranked[:MAX_SLICES]
            ],
            "warnings": _warnings(doc),
        }
        cut = _fit_list(payload, "outline", INSPECT_LIMIT - 400)  # room for the warning below
        if cut or len(ranked) > MAX_SLICES:
            shown = len(payload["outline"])
            detail = f"Showing the {shown} best matches of {len(ranked)} slices."
            payload["warnings"].append(Warning("partial", detail).as_dict())
        return _encode(payload)

    async def open_(call: OpenIn) -> bytes:
        doc = await load(call.url, call.login())
        found = next((s for s in doc.slices if s.slice_id == call.slice_id), None)
        warnings = _warnings(doc)
        if found is None:
            seen = {w["code"] for w in warnings}
            if "login_required" in seen:
                raise EngineError("not_found", "No such slice. The page asks for a login.")
            raise EngineError("not_found", "No such slice. Call /inspect for current IDs.")
        payload = {
            "slice_id": found.slice_id,
            "kind": found.kind,
            "content": found.content,
            "date": doc.date,
            "warnings": warnings,
        }
        body = _encode(payload)
        if len(body) > OPEN_LIMIT:  # Slices are far smaller; this guards new extractors.
            payload["content"] = found.content[: OPEN_LIMIT // 8]
            warnings.append(Warning("partial", "The slice was cut to fit the limit.").as_dict())
            body = _encode(payload)
        return body

    def endpoint(path: str, model: type[_Call], handler: Callable[..., Awaitable[bytes]]):
        async def handle(request: Request) -> Response:
            try:
                async with asyncio.timeout(settings.time_budget_s):
                    raw = bytearray()
                    async for chunk in request.stream():
                        raw += chunk
                        if len(raw) > MAX_REQUEST_BYTES:
                            raise EngineError("unsupported", "The request is too large.")
                    try:
                        call = model.model_validate(json.loads(raw))
                    except (ValueError, RecursionError) as exc:
                        raise EngineError("unsupported", _explain(exc)) from None
                    return _json(await handler(call))
            except EngineError as exc:
                return _error(exc.code, exc.message)
            except TimeoutError:
                return _error("internal", "The time limit was reached.")
            except Exception as exc:  # One bad page must never take the server down.
                # Exception text can quote page or account data, so log only type and place.
                where = traceback.extract_tb(exc.__traceback__)[-1]
                log.error(
                    "%s failed: %s at %s:%s", path, type(exc).__name__, where.name, where.lineno
                )
                return _error("internal", "The engine could not handle this page.")

        app.add_api_route(path, handle, methods=["POST"], response_model=None)

    endpoint("/find", FindIn, find)
    endpoint("/inspect", InspectIn, inspect)
    endpoint("/open", OpenIn, open_)

    @app.exception_handler(HTTPException)
    async def wrong_route(_: Request, exc: HTTPException) -> Response:
        if exc.status_code == 404:
            return _error("not_found", "Use POST /find, /inspect or /open.")
        return _error("unsupported", "Use POST /find, /inspect or /open.")

    return app


def _explain(exc: Exception) -> str:
    """Name the bad fields without repeating their values, which may be secret."""
    if not isinstance(exc, ValidationError):
        return "The request body is not valid JSON."
    fields = {".".join(map(str, e["loc"])) or "body" for e in exc.errors(include_input=False)}
    if "contract" in fields:
        return f"The contract field must be {CONTRACT}."
    return "Missing or invalid fields: " + ", ".join(sorted(fields)) + "."
