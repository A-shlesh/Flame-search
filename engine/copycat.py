"""Compare public pages for shared wording through POST /copycat."""

import asyncio
import re
import unicodedata
from typing import Annotated

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from .fetch import check_url
from .models import Document, EngineError

router = APIRouter()


# --- word groups ---


def shingles(doc: Document) -> set[tuple[str, ...]]:
    spans = [part.text for part in doc.slices if not part.minor]
    if sum(map(len, spans)) > 200_000:
        return set()
    # Paragraph and section breaks vary between publishers of the same article.
    body = " ".join(spans)
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", body).casefold())
    return set(zip(words, words[1:], words[2:], words[3:], words[4:]))


def group_pages(pages):
    """Require every pair in a group to overlap, so a mixed article cannot bridge groups."""
    groups = []
    for url in sorted(pages):
        words = pages[url]
        for group in groups:
            if all(10 * len(words & pages[other]) >= 7 * len(words | pages[other]) for other in group):
                group.append(url)
                break
        else:
            groups.append([url])
    return groups


# --- public comparison ---


class Comparison(BaseModel):
    model_config = ConfigDict(extra="forbid")
    urls: list[Annotated[str, Field(min_length=1, max_length=8192)]] = Field(min_length=1, max_length=12)


async def _read(load, url):
    try:
        async with asyncio.timeout(10):
            doc, warnings = await load(url, None)
    except (TimeoutError, EngineError):
        return None
    if not 200 <= doc.status < 300 or doc.status == 206 or doc.truncated or not doc.complete or any(
        w.code in {"login_required", "not_found", "partial"} for w in warnings
    ):
        return None
    groups = shingles(doc)
    return groups if len(groups) >= 12 else None


@router.post("/copycat")
async def compare(target: Comparison, request: Request):
    urls = list(dict.fromkeys(check_url(url) for url in target.urls))
    results = await asyncio.gather(*(_read(request.app.state.load, url) for url in urls))
    pages = {url: words for url, words in zip(urls, results) if words}
    groups = group_pages(pages)
    return {"source_count": len(groups), "groups": groups,
            "uncompared": [url for url in urls if url not in pages]}
