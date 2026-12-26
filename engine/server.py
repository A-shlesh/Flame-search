"""The three endpoints: validation, contract errors, time budgets and reply size limits."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import logging
import pkgutil
import time
import traceback
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.exceptions import HTTPException

from . import rank, safety, search
from .config import Settings
from .extract import count_tokens, extract
from .fetch import Fetcher, account_applies
from .models import (
    CONTRACT,
    Account,
    Candidate,
    Document,
    EngineError,
    FetchedPage,
    Hit,
    QueryContext,
    Warning,
)

log = logging.getLogger("engine")

KIB = 1024
FIND_LIMIT = INSPECT_LIMIT = 64 * KIB
OPEN_LIMIT = 256 * KIB
MAX_REQUEST_BYTES = 256 * KIB
MAX_RESULTS, MAX_SLICES, MAX_WARNINGS = 10, 200, 20
OPEN_TOP, OPEN_EACH_S = 12, 5.0  # how many results /find opens, and for how long
PAGE_CACHE_ITEMS, PAGE_CACHE_CHARS = 64, 32_000_000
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


def _as_dicts(warnings: tuple[Warning, ...]) -> list[dict]:
    return [w.as_dict() for w in warnings[:MAX_WARNINGS]]


def _log_failure(what: str, exc: Exception) -> None:
    """Exception text can quote page or account data, so log only its type and place."""
    place = traceback.extract_tb(exc.__traceback__)[-1]
    log.error("%s failed: %s at %s:%s", what, type(exc).__name__, place.name, place.lineno)


# --- teammates' modules ----------------------------------------------------------------


def _find_routers() -> list[APIRouter]:
    """The `router` of every module in this package that has one.

    A broken extra is logged and skipped, so it can't stop the three contract endpoints.
    """
    routers = []
    for info in pkgutil.iter_modules([str(Path(__file__).parent)]):
        if info.name in ("__main__", "server"):
            continue
        try:
            module = importlib.import_module(f"{__package__}.{info.name}")
        except Exception as exc:
            _log_failure(f"Loading {info.name}", exc)
            continue
        if isinstance(router := getattr(module, "router", None), APIRouter):
            routers.append(router)
    return routers


def _make_hook(module: str, factory: str) -> Any:
    """Call engine/<module>.py's factory if the file exists. None means: hook not used."""
    if importlib.util.find_spec(f"{__package__}.{module}") is None:
        return None
    try:
        return getattr(importlib.import_module(f"{__package__}.{module}"), factory)()
    except Exception as exc:
        _log_failure(f"Loading {module}", exc)
        return None


# --- pages ----------------------------------------------------------------------------


class _Pages:
    """Extracted, cleaned pages, so /open doesn't redo the work of /inspect.

    The key is the fetched page itself: changed content is never served from here, and the
    fetcher still decides who may see which page. In memory only.
    """

    def __init__(self) -> None:
        self._items: OrderedDict[FetchedPage, tuple[Document, tuple[Warning, ...]]] = OrderedDict()
        self._chars = 0

    async def read(self, page: FetchedPage) -> tuple[Document, tuple[Warning, ...]]:
        if page in self._items:
            self._items.move_to_end(page)
            return self._items[page]
        done = await asyncio.to_thread(self._work, page)
        if page not in self._items:
            self._items[page] = done
            self._chars += self._size(page)
        while len(self._items) > PAGE_CACHE_ITEMS or self._chars > PAGE_CACHE_CHARS:
            old, _ = self._items.popitem(last=False)
            self._chars -= self._size(old)
        return done

    @staticmethod
    def _size(page: FetchedPage) -> int:
        return len(page.text) + len(page.raw)

    @staticmethod
    def _work(page: FetchedPage) -> tuple[Document, tuple[Warning, ...]]:
        doc, warnings = safety.clean(extract(page))
        return doc, tuple(warnings)


# --- app ------------------------------------------------------------------------------


def create_app(
    settings: Settings | None = None,
    fetcher: Fetcher | None = None,
    provider: search.WebProvider | None = None,
) -> FastAPI:
    settings = settings or Settings.load()
    hooks = []
    if fetcher is None:
        renderer = _make_hook("browser", "make_renderer")
        authenticator = _make_hook("login", "make_authenticator")
        hooks = [hook for hook in (renderer, authenticator) if hasattr(hook, "aclose")]
        fetcher = Fetcher(
            renderer=renderer,
            authenticator=authenticator,
            timeout_s=min(12.0, settings.time_budget_s * 2 / 3),
        )
    provider = provider or search.make_provider(settings)
    pages = _Pages()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await fetcher.aclose()
        await provider.aclose()
        for hook in hooks:
            await hook.aclose()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    async def load(url: str, account: Account | None) -> tuple[Document, tuple[Warning, ...]]:
        """Fetch, extract and clean one page. Extras get this as request.app.state.load."""
        page = await fetcher.fetch(url, account)
        if page.status in (403, 429, 451, 503):
            raise EngineError("blocked", f"The site refused the request (HTTP {page.status}).")
        if page.status >= 400 and page.status not in (401, 404, 410):
            raise EngineError("internal", f"The site answered HTTP {page.status}.")
        return await pages.read(page)

    async def open_hit(hit: Hit, account: Account | None, seconds: float) -> Candidate:
        """Open one search result. Never raises: a page that fails is reported as such."""
        private = account is not None  # true even if opening fails
        try:
            async with asyncio.timeout(seconds):
                doc, warnings = await load(hit.url, account)
        except TimeoutError:
            return Candidate(hit, None, problem="timeout", private=private)
        except EngineError as exc:
            if isinstance(exc.__cause__, (TimeoutError, httpx.TimeoutException)):
                return Candidate(hit, None, problem="timeout", private=private)
            problem = exc.code if exc.code in ("blocked", "not_found") else ""
            return Candidate(hit, None, problem=problem, private=private)
        except Exception as exc:
            _log_failure("Opening a result", exc)
            return Candidate(hit, None, private=private)
        problem = "not_found" if doc.status in (404, 410) else ""
        return Candidate(hit, doc, warnings, problem, private)

    async def find(call: FindIn) -> bytes:
        deadline = time.monotonic() + settings.time_budget_s
        age = call.freshness.max_age_days if call.freshness else None
        context = QueryContext(call.query, call.role, age)
        account = call.login() if call.source else None  # only ever for the site it came with
        if not call.query.strip():
            hits = []
        elif call.source:
            hits = await search.site_search(
                fetcher, call.source.search_url, call.query, account
            )
        else:
            hits = await provider.search(call.query, 20, age)

        # Open the most promising hits, but keep them in the source's own order.
        best = {item.hit.url for item in rank.rank_hits(hits, context)[:OPEN_TOP]}
        hits = [hit for hit in hits if hit.url in best]
        seconds = min(OPEN_EACH_S, (deadline - time.monotonic()) / 2)

        def account_for(hit: Hit) -> Account | None:
            # A result can link to another site, which must not get the account.
            home = call.source.search_url if call.source else ""
            return account if account_applies(account, home, hit.url) else None

        found = await asyncio.gather(*(open_hit(h, account_for(h), seconds) for h in hits))
        try:
            async with asyncio.timeout((deadline - time.monotonic()) * 0.9):
                ranked = await rank.rank_candidates(list(found), context)
        except Exception as exc:  # includes TimeoutError: a plain order beats no answer
            _log_failure("Ranking", exc)
            ranked = rank.rank_hits(hits, context)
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
        doc, warnings = await load(call.url, call.login())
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
            "warnings": _as_dicts(warnings),
        }
        cut = _fit_list(payload, "outline", INSPECT_LIMIT - 400)  # room for the warning below
        if cut or len(ranked) > MAX_SLICES:
            shown = len(payload["outline"])
            detail = f"Showing the {shown} best matches of {len(ranked)} slices."
            payload["warnings"].append(Warning("partial", detail).as_dict())
        return _encode(payload)

    async def open_(call: OpenIn) -> bytes:
        doc, page_warnings = await load(call.url, call.login())
        found = next((s for s in doc.slices if s.slice_id == call.slice_id), None)
        warnings = _as_dicts(page_warnings)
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
                _log_failure(path, exc)
                return _error("internal", "The engine could not handle this page.")

        app.add_api_route(path, handle, methods=["POST"], response_model=None)

    endpoint("/find", FindIn, find)
    endpoint("/inspect", InspectIn, inspect)
    endpoint("/open", OpenIn, open_)

    # Extras come last, so they can't replace a contract endpoint.
    app.state.settings = settings
    app.state.load = load
    for router in _find_routers():
        app.include_router(router)

    @app.exception_handler(EngineError)
    async def extra_failed(_: Request, exc: EngineError) -> Response:
        return _error(exc.code, exc.message)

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
