"""Compare the engine with a plain web search and with BM25 alone, on the same questions.

    python -m quality.run plain            # one of: plain, bm25, engine, search
    python -m quality.run engine --note "without the prize list"

Needs TAVILY_API_KEY. Every web reply is kept in .cache/quality and used again, with the time it took,
so a repeated run costs no searches and compares code, not luck. --most stops at that many new searches.
Kept replies come back at once; add --timed to wait as long as they took, which is needed to compare speed.

All three are marked the same way, on the text an agent is given for each of the first three pages:
  plain    the search's own order and its own preview of each page
  bm25     the same 10 pages, ordered by BM25, and the best section of each by BM25
  engine   /find, /inspect, then /open of the first section
  search   /search, what an agent's `search` tool gives: previews if they answer, else sections and previews
"""

import argparse
import asyncio
import hashlib
import json
import os
import pickle
import re
import time
from pathlib import Path
from statistics import median
from urllib.parse import urlsplit

import httpx

from engine import search, server
from engine.config import ENV_FILE, Settings
from engine.extract import count_tokens
from engine.fetch import Fetcher
from engine.models import EngineError
from engine.match import bm25
from engine.sources import WithSources

HERE = Path(__file__).parent
KEEP = Path(os.environ.get("QUALITY_CACHE") or HERE.parent / ".cache")
CACHE, RESULTS = KEEP / "quality", KEEP / "quality-results"
AT_ONCE, AT_ONCE_TIMED = 6, 3


class Kept:
    """Replies kept on disk."""

    timed = False

    def __init__(self, folder: str, most: int | None = None):
        self.folder, self.most, self.new = CACHE / folder, most, 0
        self.folder.mkdir(parents=True, exist_ok=True)

    async def get(self, key, work):
        path = self.folder / hashlib.sha256(repr(key).encode()).hexdigest()[:32]
        if path.exists():
            seconds, good, found = pickle.loads(path.read_bytes())
            await asyncio.sleep(seconds if self.timed else 0)
        else:
            if self.most is not None and self.new >= self.most:
                raise SystemExit(f"Stopped after {self.new} new searches.")
            self.new += 1
            began = time.monotonic()
            try:
                good, found = True, await work()
            except EngineError as exc:
                good, found = False, (exc.code, exc.message, isinstance(exc.__cause__, (TimeoutError, httpx.TimeoutException)))
            part = path.with_suffix(f".{os.getpid()}")  # another run may read or write the same one
            part.write_bytes(pickle.dumps((time.monotonic() - began, good, found)))
            part.replace(path)
        if good:
            return found
        raise EngineError(*found[:2]) from (TimeoutError() if found[2] else None)


class KeptSearch(search.TavilyProvider):
    def __init__(self, key: str, kept: Kept):
        super().__init__(key)
        self.kept = kept

    async def search(self, query, limit, max_age_days, sites=()):
        work = lambda: super(KeptSearch, self).search(query, limit, max_age_days, sites)
        return await self.kept.get(("search", query, limit, max_age_days, tuple(sites)), work)

    async def pages(self, query: str) -> list[dict]:
        """The plain search: previews and the whole text of ten pages, in one call."""
        async def work():
            reply = await self._client.post(
                self.URL, headers={"Authorization": f"Bearer {self._key}"}, timeout=40,
                json={"query": query, "max_results": 10, "include_raw_content": True})
            reply.raise_for_status()
            return reply.json()["results"]
        return await self.kept.get(("pages", query), work)


class KeptFetcher(Fetcher):
    def __init__(self, kept: Kept, **more):
        super().__init__(**more)
        self.kept, self.pages = kept, {}

    async def fetch(self, url, account=None, seconds=None):
        if url not in self.pages:  # like the real cache: /inspect gets the very page /find opened
            self.pages[url] = await self.kept.get(url, lambda: super(KeptFetcher, self).fetch(url, account, seconds))
        return self.pages[url]


class KeptTransport(httpx.AsyncBaseTransport):
    """For the free registers and the encyclopedia."""

    def __init__(self, inner, kept: Kept):
        self.inner, self.kept = inner, kept

    async def handle_async_request(self, request):
        async def work():
            reply = await self.inner.handle_async_request(request)
            body = await reply.aread()
            headers = [(k, v) for k, v in reply.headers.items() if k not in ("content-encoding", "content-length", "transfer-encoding")]
            return reply.status_code, headers, body
        status, headers, body = await self.kept.get((request.method, str(request.url)), work)
        return httpx.Response(status, headers=headers, content=body, request=request)

    async def aclose(self):
        await self.inner.aclose()


# --- the three ways to answer: each returns [(url, text given to the agent, trust)] ---


async def plain(web: KeptSearch, question: str):
    return [(p["url"], f"{p['title']}\n{p['content']}", None) for p in (await web.pages(question))[:3]]


def cut(text: str, size: int = 1200) -> list[str]:
    parts = [""]
    for line in text.split("\n"):
        if len(parts[-1]) + len(line) > size and parts[-1]:
            parts.append("")
        parts[-1] += line[:4 * size] + "\n"
    return parts


async def only_bm25(web: KeptSearch, question: str):
    pages = [(p["url"], p["title"], p.get("raw_content") or p["content"]) for p in await web.pages(question)]
    scores = bm25(question, [f"{title}\n{text}" for _, title, text in pages])
    found = []
    for i in sorted(range(len(pages)), key=lambda i: -scores[i])[:3]:
        parts = cut(pages[i][2])
        worth = bm25(question, parts)
        found.append((pages[i][0], parts[max(range(len(parts)), key=lambda n: worth[n])], None))
    return found


async def engine(client: httpx.AsyncClient, question: str):
    async def call(path, **body):
        reply = (await client.post(path, json={"contract": "agent-search/1", **body})).json()
        return reply if "error" not in reply else {}

    found = []
    for hit in (await call("/find", query=question, role=None, freshness=None)).get("results", [])[:3]:
        outline = (await call("/inspect", url=hit["url"], query=question)).get("outline")
        part = await call("/open", url=hit["url"], slice_id=outline[0]["slice_id"]) if outline else {}
        found.append((hit["url"], part.get("content", ""), hit["trust"]))
    return found


async def quick(client: httpx.AsyncClient, question: str):
    reply = (await client.post("/search", json={"contract": "agent-search/1", "query": question})).json()
    return [(hit["url"], f"{hit['title']}\n{hit['passage']}\n{hit.get('preview', '')}", hit["trust"]) for hit in reply.get("results", [])]


# --- marking ---


def mark(item: dict, found: list, seconds: float) -> dict:
    holds = [bool(item["answer"]) and bool(re.search(item["answer"], text, re.I)) for _, text, _ in found]
    own = [any(f".{urlsplit(url).hostname}".endswith(f".{site}") for site in item["sites"]) for url, *_ in found]
    return {
        "id": item["id"], "kind": item["kind"], "question": item["question"], "seconds": round(seconds, 2),
        "first": holds[:1] == [True], "any": any(holds), "official_first": own[:1] == [True],
        "official_right": any(a and b for a, b in zip(holds, own)), "has_official": bool(item["sites"]),
        "tokens_first": sum(count_tokens(text) for _, text, _ in found[:1]), "tokens": sum(count_tokens(t) for _, t, _ in found),
        "trusted": any((trust or 0) >= 0.8 for *_, trust in found),
        "pages": [[url, trust, " ".join(text.split())[:300]] for url, text, trust in found],
    }


def show(name: str, marks: list[dict]) -> None:
    real = [m for m in marks if m["kind"] != "no answer"]
    own, none = [m for m in real if m["has_official"]], [m for m in marks if m["kind"] == "no answer"]
    total = lambda key, rows: f"{sum(m[key] for m in rows)}/{len(rows)}"
    print(f"{name}: answer in 1st {total('first', real)}, in first 3 {total('any', real)} | official site 1st "
          f"{total('official_first', own)}, official and right {total('official_right', own)} | tokens 1st "
          f"{median(m['tokens_first'] for m in real):.0f}, all 3 {median(m['tokens'] for m in real):.0f} | "
          f"seconds {median(m['seconds'] for m in real):.1f}, slowest {max(m['seconds'] for m in real):.1f}")
    print("   1st by kind:", ", ".join(f"{k} {total('first', [m for m in real if m['kind'] == k])}" for k in dict.fromkeys(m["kind"] for m in real)),
          f"| no answer exists, but a trusted page was shown: {total('trusted', none)}")


async def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("way", choices=("plain", "bm25", "engine", "search"))
    ask.add_argument("--set", choices=("open", "locked", "second"), default="open")
    ask.add_argument("--env", type=Path, default=ENV_FILE)
    ask.add_argument("--most", type=int, default=100)
    ask.add_argument("--note", default="")
    ask.add_argument("--misses", action="store_true")
    ask.add_argument("--timed", action="store_true")
    args = ask.parse_args()
    Kept.timed = args.timed
    settings = Settings.load(args.env)
    items = [q for q in json.loads((HERE / "questions.json").read_text(encoding="utf-8")) if q["set"] == args.set]
    searches = Kept("searches", args.most)
    web = KeptSearch(settings.tavily_api_key, searches)
    gate = asyncio.Semaphore(AT_ONCE_TIMED if args.timed else AT_ONCE)

    async def all_of(way, source):
        async def one(item):
            async with gate:
                began = time.monotonic()
                try:
                    found = await way(source, item["question"])
                except (httpx.HTTPError, EngineError) as exc:
                    print("failed:", item["id"], type(exc).__name__)
                    found = []
                return mark(item, found, time.monotonic() - began)
        return await asyncio.gather(*map(one, items))

    if args.way in ("engine", "search"):
        provider = WithSources(web)
        provider._client._transport = KeptTransport(provider._client._transport, Kept("registers"))
        modules = server._load_modules()
        fetcher = KeptFetcher(Kept("pages"), renderer=server._make_hook(modules.get("browser"), "make_renderer"))
        app = server.create_app(settings, fetcher, provider)
        async with app.router.lifespan_context(app):
            await asyncio.sleep(5)  # the public lists load when a server starts
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://engine", timeout=60) as client:
                marks = await all_of({"engine": engine, "search": quick}[args.way], client)
            if fetcher._renderer:
                await fetcher._renderer.aclose()
    else:
        marks = await all_of({"plain": plain, "bm25": only_bm25}[args.way], web)
        await web.aclose()
    name = " ".join(filter(None, (args.way, args.set, args.note)))
    show(name, marks)
    print(f"   new paid searches: {searches.new}")
    if args.misses:
        for m in marks:
            if not m["first"] and m["kind"] != "no answer":
                print(f"\n{m['id']} {m['question']} | in first 3: {m['any']}")
                for page in m["pages"]:
                    print("    ", page[1], page[0][:110], "|", page[2][:160])
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / (re.sub(r"\W+", "-", name) + ".json")).write_text(json.dumps(marks, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
