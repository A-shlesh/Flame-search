"""The three endpoints: validation, contract errors, time budgets and reply size limits."""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import pkgutil
import re
import time
import traceback
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

import httpx
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.exceptions import HTTPException

from . import rank, rerank, safety, search, sections, sources
from .config import Settings
from .extract import count_tokens, extract
from .fetch import PDF, Fetcher, account_applies
from .injection import classify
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

log = logging.getLogger("engine")

KIB = 1024
FIND_LIMIT = INSPECT_LIMIT = 64 * KIB
OPEN_LIMIT = 256 * KIB
MAX_REQUEST_BYTES = 256 * KIB
MAX_RESULTS, MAX_WARNINGS = 10, 20
SEARCH_S = 4.0  # for one try at searching; a failed search gets a second
OPEN_TOP, OPEN_EACH_S = 6, 4.0  # how many results /find opens, and for how long
LEAD, GRACE_S = 3, 0.4  # once the most promising few are read, the rest get this long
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


class SearchIn(_Call):
    query: str
    max_age_days: Annotated[int, Field(gt=0)] | None = None
    deep: bool = False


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
        if hasattr(provider, "warm"):  # load public lists before the first question
            provider.warm()
        yield
        await fetcher.aclose()
        await provider.aclose()
        for hook in hooks:
            await hook.aclose()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    arriving: dict[str, asyncio.Task] = {}  # large files on their way

    async def download(url: str, seconds: float) -> FetchedPage:
        """A file that goes on arriving when /find stops waiting, so that /inspect needn't start again."""
        if url not in arriving:
            task = arriving[url] = asyncio.create_task(fetcher.fetch(url, None, settings.time_budget_s))
            task.add_done_callback(lambda done: (arriving.pop(url, None), done.cancelled() or done.exception()))
        try:
            async with asyncio.timeout(seconds):
                return await asyncio.shield(arriving[url])
        except TimeoutError as exc:
            raise EngineError("internal", "The page took too long to respond.") from exc

    async def load(
        url: str, account: Account | None, seconds: float | None = None, slice_id: str = ""
    ) -> tuple[Document, tuple[Warning, ...]]:
        """Fetch, extract and clean one page. Extras get this as request.app.state.load.

        `seconds` is the time left. With a `slice_id`, a PDF is only read as far as needed.
        """
        seconds = settings.time_budget_s if seconds is None else seconds
        deadline = time.monotonic() + seconds - min(1.5, seconds / 6)  # time left to reply
        left = deadline - time.monotonic()
        if not account and PDF_ADDRESS.search(url):
            page = await download(url, left)
        else:
            page = await fetcher.fetch(url, account, left)
        if page.status == 429 and deadline - time.monotonic() > 2 * PAUSE_S:  # asked too often: once more, later
            await asyncio.sleep(PAUSE_S)
            page = await fetcher.fetch(url, account, deadline - time.monotonic())
        if page.status == 429:
            raise EngineError("blocked", BUSY_SITE)
        if page.status in (403, 451, 503):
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
            elif exc.code in ("blocked", "not_found", "unsupported"):
                problem = exc.code
        except Exception as exc:
            _log_failure("Opening a result", exc)
        return Candidate(hit, doc, warnings, problem, private=account is not None)

    async def look_up(call: FindIn) -> list[Hit]:
        """What the web search, or the site's own search, finds for a question."""
        if not call.query.strip():
            return []

        async def lookup(query: str) -> list[Hit]:
            if call.source:
                return await search.site_search(fetcher, call.source.search_url, query, call.login())
            # A question sent with a login goes to the web search only, not to the registers as well.
            web = getattr(provider, "web", provider) if call.account else provider
            return await web.search(query, 20, call.freshness.max_age_days if call.freshness else None)

        return await search.search_for_role(lookup, call.query, call.role, min(SEARCH_S, settings.time_budget_s / 3))

    async def read_pages(call: FindIn, hits: list[Hit], deadline: float) -> list[rank.RankedHit]:
        """Open the most promising results and rank them on what they say."""
        age = call.freshness.max_age_days if call.freshness else None
        account = call.login() if call.source else None  # only ever for the site it came with
        context = QueryContext(call.query, call.role, age, private=account is not None)

        # Open the most promising hits, but keep them in the source's own order.
        best = [item.hit.url for item in rank.rank_hits(hits, context)[:OPEN_TOP]]
        hits = [hit for hit in hits if hit.url in best]
        seconds = min(OPEN_EACH_S, (deadline - time.monotonic()) / 2)

        def account_for(hit: Hit) -> Account | None:
            # A result can link to another site, which must not get the account.
            home = call.source.search_url if call.source else ""
            return account if account_applies(account, home, hit.url) else None

        opening = {h.url: asyncio.create_task(open_hit(h, account_for(h), seconds)) for h in hits}
        if opening:
            await asyncio.wait([opening[url] for url in best[:LEAD]])
            _, late = await asyncio.wait(opening.values(), timeout=GRACE_S)
            for task in late:
                task.cancel()
            await asyncio.gather(*late, return_exceptions=True)
        found = [
            Candidate(h, None, problem="timeout", private=account_for(h) is not None)
            if opening[h.url].cancelled() else opening[h.url].result()
            for h in hits
        ]
        try:
            async with asyncio.timeout((deadline - time.monotonic()) * 0.9):
                ranked = await rank.rank_candidates(list(found), context)
        except Exception as exc:  # includes TimeoutError: a plain order beats no answer
            _log_failure("Ranking", exc)
            ranked = rank.rank_hits(hits, context)
        shown = {item.hit.url for item in ranked[:3]}
        for hit in hits:
            if hit.url in arriving and hit.url not in shown:
                arriving[hit.url].cancel()
        return ranked

    async def find(call: FindIn) -> bytes:
        deadline = time.monotonic() + settings.time_budget_s
        ranked = await read_pages(call, await look_up(call), deadline)
        payload = {
            "results": [
                {
                    "url": item.hit.url,
                    "title": _clean_title(item.hit),
                    "date": item.hit.date,
                    "trust": item.trust,
                    "why": item.why[:300],
                }
                for item in ranked[:MAX_RESULTS]
            ]
        }
        _fit_list(payload, "results", FIND_LIMIT)
        return _encode(payload)

    async def answer(call: SearchIn) -> bytes:
        """The best three pages, each with the text that answers: at once from the search's own passages if
        the first one clearly does, else from the pages themselves."""
        deadline = time.monotonic() + settings.time_budget_s
        asked = FindIn(contract=CONTRACT, query=call.query, role=None,
                       freshness=Freshness(max_age_days=call.max_age_days) if call.max_age_days else None)
        hits = await look_up(asked)
        ranked, sure = [], False
        if not call.deep:
            ranked, sure = await rank.rank_previews(hits, QueryContext(call.query, max_age_days=call.max_age_days))
        if not sure:
            ranked = await read_pages(asked, hits, deadline)
        previews = {hit.url: hit.snippet for hit in hits}

        async def shown(item: rank.RankedHit) -> dict:
            hit = item.hit
            result = {"url": hit.url, "title": _clean_title(hit), "date": hit.date, "trust": item.trust, "why": item.why}
            copy = _copy(hit.url, previews.get(hit.url) or hit.snippet)
            preview = copy.text if copy else ""
            if sure:
                return result | {"passage": preview, "from": "search preview"}
            passage, notes = "", []
            try:
                page = json.loads(await inspect(InspectIn(contract=CONTRACT, url=hit.url, query=call.query)))
                notes = [w["detail"] for w in page["warnings"] if w["code"] in ("injection", "outdated", "login_required")]
                if page["outline"]:
                    part = await open_(OpenIn(contract=CONTRACT, url=hit.url, slice_id=page["outline"][0]["slice_id"]))
                    passage = json.loads(part)["content"]
            except EngineError as exc:
                notes = [exc.message]
            result |= {"passage": passage or preview, "from": "page" if passage else "search preview"}
            if passage and preview and not sections.holds(passage, preview):
                result["preview"] = preview
            return result | ({"note": " ".join(notes)[:300]} if notes else {})

        payload = {"results": list(await asyncio.gather(*map(shown, ranked[:3])))}
        _fit_list(payload, "results", FIND_LIMIT)
        return _encode(payload)

    async def inspect(call: InspectIn) -> bytes:
        told = "" if call.account else sources.passage(call.url, call.query)
        copy = _copy(call.url, sections.best_lines(told, call.query)) if told else None
        try:
            doc, warnings = await load(call.url, call.login(), COPY_S if copy else None)
        except TimeoutError:
            if not copy:
                raise
            note = Warning("partial", SLOW_COPY)
            return _encode({"outline": [_listed(copy, [copy])], "warnings": _as_dicts([note])})
        except EngineError as exc:
            if not copy or exc.code not in ("blocked", "internal"):
                raise
            note = Warning("partial", SLOW_COPY)
            return _encode({"outline": [_listed(copy, [copy])], "warnings": _as_dicts([note])})
        slices = sections.whole_tables(sections.tidy(doc).slices)
        ranked = await asyncio.to_thread(rerank.score_slices, slices, call.query, doc.title)
        listed = await asyncio.to_thread(sections.outline, ranked, call.query, doc.title, slices)
        listed = await asyncio.to_thread(
            sections.with_told, listed, slices, told, call.query, lambda text: _copy(call.url, text))
        payload = {
            "outline": [_listed(item, listed, sections.edition(doc)) for item in listed],
            "warnings": _as_dicts(warnings),
        }
        if len(listed) < len(slices) or any("~" in item.slice_id for item in listed):
            detail = f"Best of {len(slices)} sections. Inspect again for others."
            payload["warnings"].append(Warning("partial", detail).as_dict())
        return _encode(payload)

    async def open_(call: OpenIn) -> bytes:
        copies = {part: _copy(call.url, sources.copied(call.url, part)) for part in call.slice_id.split("+") if part.startswith("w-")}
        page_ids = "+".join(part for part in call.slice_id.split("+") if part not in copies)
        if page_ids:
            doc, page_warnings = await load(call.url, call.login(), slice_id=page_ids)
            found = sections.find(doc, page_ids)
            if found and copies:
                found = sections.together([found, *copies.values()]) if all(copies.values()) else None
        else:
            doc, page_warnings = Document(call.url, 200, "", None, ()), ()
            found = next(iter(copies.values()))
        warnings = _as_dicts(page_warnings)
        if found is None:
            seen = {w["code"] for w in warnings}
            if "login_required" in seen:
                raise EngineError("not_found", "No such slice. The page asks for a login.")
            raise EngineError("not_found", "No such slice. Call /inspect for current IDs.")
        payload = {
            "slice_id": found.slice_id,
            "kind": found.kind,
            "content": sections.content(found, sections.edition(doc)),
            "date": doc.date,
            "warnings": warnings,
        }
        body = _encode(payload)
        if len(body) > OPEN_LIMIT:  # Slices are far smaller; this guards new extractors.
            payload["content"] = payload["content"][: OPEN_LIMIT // 8]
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

    endpoint("/search", SearchIn, answer)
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


PDF_ADDRESS = re.compile(r"\.pdf(?:$|[?#])|/pdf/", re.I)
SLOW_COPY = "The page could not be opened. This is the web search's own copy of a passage."
PAUSE_S = 1.2
BUSY_SITE = "The site refused the request (HTTP 429)."
COPY_S = 7.0  # how long a page may take if the web search's copy of its passage can stand in


def _clean_title(hit: Hit) -> str:
    """A result's title, or its site if the title gives orders to an AI."""
    return hit.title if classify(hit.title) == "none" else (urlsplit(hit.url).hostname or "")


def _listed(item: Slice, listed: list[Slice], edition: str = "") -> dict:
    """One line of the outline."""
    return {
        "slice_id": item.slice_id, "kind": item.kind, "title": sections.short_title(item, listed),
        "tokens": count_tokens(sections.content(item, edition)),
    }


def _copy(url: str, told: str) -> Slice | None:
    """The web search's own copy of a passage as a slice, cleaned like any page."""
    if not told:
        return None
    title = "Passage from the web search"
    item = Slice(sources.keep_copy(url, told), "section", title, (title,), told)
    return safety.clean(Document(url, 200, title, None, (item,)))[0].slices[0]


def _explain(exc: Exception) -> str:
    """Name the bad fields without repeating their values, which may be secret."""
    if not isinstance(exc, ValidationError):
        return "The request body is not valid JSON."
    fields = {".".join(map(str, e["loc"])) or "body" for e in exc.errors(include_input=False)}
    if "contract" in fields:
        return f"The contract field must be {CONTRACT}."
    return "Missing or invalid fields: " + ", ".join(sorted(fields)) + "."
