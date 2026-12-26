"""The three endpoints: validation, contract errors, time budgets and reply size limits."""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import pkgutil
import time
import traceback
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, Literal
from weakref import WeakKeyDictionary

import httpx
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.exceptions import HTTPException

from . import rank, rerank, safety, search
from .config import Settings
from .extract import count_tokens, extract
from .fetch import PDF, Fetcher, account_applies
from .models import (
    CONTRACT,
    Account,
    Candidate,
    Document,
    EngineError,
    FetchedPage,
    Hit,
    QueryContext,
    Slice,
    Warning,
)
from .pdf import read_pdf
from .sections import tidy

log = logging.getLogger("engine")

KIB = 1024
FIND_LIMIT = INSPECT_LIMIT = 64 * KIB
OPEN_LIMIT = 256 * KIB
MAX_REQUEST_BYTES = 256 * KIB
MAX_RESULTS, MAX_WARNINGS = 10, 20
# Pages with more slices than LIST_ALL get a short outline: best matches, then main sections.
LIST_ALL, BEST, MAIN_SECTIONS = 40, 20, 25
MINOR_PLACES = 2  # how far a minor slice drops in the ranking
SEARCH_S = 4.0  # for one try at searching; a failed search gets a second
OPEN_TOP, OPEN_EACH_S = 12, 5.0  # how many results /find opens, and for how long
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


def _main_sections(slices: Sequence[Slice]) -> list[Slice]:
    """The first slice of each main section, by the shortest path that tells sections apart."""
    slices = [item for item in slices if not item.minor]
    for depth in range(1, max((len(item.path) for item in slices), default=0) + 1):
        firsts: dict[tuple[str, ...], Slice] = {}
        for item in slices:
            firsts.setdefault(item.path[:depth], item)
        if len(firsts) > 1:
            return list(firsts.values())
    return []


def _outline(slices: Sequence[Slice], ranked: list[Slice]) -> list[Slice]:
    """What /inspect lists: everything on a short page, else the best and the main sections."""
    places = {item.slice_id: i + MINOR_PLACES * item.minor for i, item in enumerate(ranked)}
    ranked = sorted(ranked, key=lambda item: (places[item.slice_id], item.minor))
    if len(slices) <= LIST_ALL:
        return ranked
    best = ranked[:BEST]
    sections = [item for item in _main_sections(slices) if item not in best]
    return best + sections[:MAIN_SECTIONS]


def _as_dicts(warnings: tuple[Warning, ...]) -> list[dict]:
    return [w.as_dict() for w in warnings[:MAX_WARNINGS]]


def _log_failure(what: str, exc: Exception) -> None:
    """Exception text can quote page or account data, so log only its type and place."""
    place = traceback.extract_tb(exc.__traceback__)[-1]
    log.error("%s failed: %s at %s:%s", what, type(exc).__name__, place.name, place.lineno)


# --- teammates' modules ----------------------------------------------------------------


def _load_modules() -> dict[str, ModuleType]:
    """Every module in this package by name. A broken one is logged and skipped."""
    modules = {}
    for info in pkgutil.iter_modules([str(Path(__file__).parent)]):
        if info.name in ("__main__", "server"):
            continue
        try:
            modules[info.name] = importlib.import_module(f"{__package__}.{info.name}")
        except Exception as exc:
            _log_failure(f"Loading {info.name}", exc)
    return modules


def _make_hook(module: ModuleType | None, factory: str) -> Any:
    """The browser or login hook, or None if its file is missing or fails."""
    if module is None:
        return None
    try:
        return getattr(module, factory)()
    except Exception as exc:
        _log_failure(factory, exc)
        return None


# A PDF read may wait for its turn, so it must not hold up web pages.
_readers = ThreadPoolExecutor(8, "read")
_pdf_readers = ThreadPoolExecutor(8, "read-pdf")


def _read(
    page: FetchedPage, deadline: float, slice_id: str
) -> tuple[Document, tuple[Warning, ...]]:
    is_pdf = page.content_type == PDF
    found = read_pdf(page, deadline, slice_id) if is_pdf else extract(page)
    doc, warnings = safety.clean(found)
    return doc, (*(Warning("partial", note) for note in found.notes), *warnings)


# --- app ------------------------------------------------------------------------------


def create_app(
    settings: Settings | None = None,
    fetcher: Fetcher | None = None,
    provider: search.WebProvider | None = None,
) -> FastAPI:
    settings = settings or Settings.load()
    modules = _load_modules()
    hooks = []
    if fetcher is None:
        renderer = _make_hook(modules.get("browser"), "make_renderer")
        authenticator = _make_hook(modules.get("login"), "make_authenticator")
        hooks = [hook for hook in (renderer, authenticator) if hasattr(hook, "aclose")]
        fetcher = Fetcher(
            renderer=renderer,
            authenticator=authenticator,
            timeout_s=min(12.0, settings.time_budget_s * 2 / 3),
        )
    provider = provider or search.make_provider(settings)
    # Extracted pages, each kept only as long as the fetcher keeps the page itself.
    pages: WeakKeyDictionary[FetchedPage, tuple[Document, tuple[Warning, ...]]] = (
        WeakKeyDictionary()
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await asyncio.to_thread(rerank.model)  # so the first request doesn't wait for it
        yield
        await fetcher.aclose()
        await provider.aclose()
        for hook in hooks:
            await hook.aclose()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    async def load(
        url: str, account: Account | None, seconds: float | None = None, slice_id: str = ""
    ) -> tuple[Document, tuple[Warning, ...]]:
        """Fetch, extract and clean one page. Extras get this as request.app.state.load.

        `seconds` is the time left. With a `slice_id`, a PDF is only read as far as needed.
        """
        seconds = settings.time_budget_s if seconds is None else seconds
        deadline = time.monotonic() + seconds - min(1.5, seconds / 6)  # time left to reply
        page = await fetcher.fetch(url, account, deadline - time.monotonic())
        if page.status in (403, 429, 451, 503):
            raise EngineError("blocked", f"The site refused the request (HTTP {page.status}).")
        if page.status >= 400 and page.status not in (401, 404, 410):
            raise EngineError("internal", f"The site answered HTTP {page.status}.")
        if page in pages:
            return pages[page]
        readers = _pdf_readers if page.content_type == PDF else _readers
        result = await asyncio.get_running_loop().run_in_executor(
            readers, _read, page, deadline, slice_id
        )
        if result[0].complete:  # a result cut short must be read again next time
            pages[page] = result
        return result

    async def open_hit(hit: Hit, account: Account | None, seconds: float) -> Candidate:
        """Open one search result. Never raises: a page that fails is reported as such."""
        doc, warnings, problem = None, (), ""
        try:
            async with asyncio.timeout(seconds):
                doc, warnings = await load(hit.url, account, seconds)
            if doc.status in (404, 410):
                problem = "not_found"
        except TimeoutError:
            problem = "timeout"
        except EngineError as exc:
            if isinstance(exc.__cause__, (TimeoutError, httpx.TimeoutException)):
                problem = "timeout"
            elif exc.code in ("blocked", "not_found"):
                problem = exc.code
        except Exception as exc:
            _log_failure("Opening a result", exc)
        return Candidate(hit, doc, warnings, problem, private=account is not None)

    async def find(call: FindIn) -> bytes:
        deadline = time.monotonic() + settings.time_budget_s
        age = call.freshness.max_age_days if call.freshness else None
        account = call.login() if call.source else None  # only ever for the site it came with
        context = QueryContext(call.query, call.role, age, private=account is not None)
        async def lookup(query: str) -> list[Hit]:
            if call.source:
                return await search.site_search(fetcher, call.source.search_url, query, account)
            return await provider.search(query, 20, age)

        hits = []
        if call.query.strip():
            hits = await search.search_for_role(
                lookup, call.query, call.role, min(SEARCH_S, settings.time_budget_s / 3)
            )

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
        doc = tidy(doc)
        ranked = await asyncio.to_thread(rerank.order_slices, doc.slices, call.query)
        payload = {
            "outline": [
                {
                    "slice_id": item.slice_id,
                    "kind": item.kind,
                    "title": item.title,
                    "tokens": count_tokens(item.content),
                }
                for item in _outline(doc.slices, ranked)
            ],
            "warnings": _as_dicts(warnings),
        }
        _fit_list(payload, "outline", INSPECT_LIMIT - 400)  # room for the warning below
        if left_out := len(ranked) - len(payload["outline"]):
            detail = (
                f"{left_out} of {len(ranked)} slices were left out. Listed: the best matches and "
                "the main sections. Inspect again with other words to find more."
            )
            payload["warnings"].append(Warning("partial", detail).as_dict())
        return _encode(payload)

    async def open_(call: OpenIn) -> bytes:
        doc, page_warnings = await load(call.url, call.login(), slice_id=call.slice_id)
        # The joined sections /inspect lists come first, then the finer ones page watch reports.
        slices = (*tidy(doc).slices, *doc.slices)
        found = next((s for s in slices if s.slice_id == call.slice_id), None)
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
    app.state.load = load
    for module in modules.values():
        if isinstance(router := getattr(module, "router", None), APIRouter):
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
