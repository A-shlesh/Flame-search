"""Backup web search through You.com."""

import asyncio
import os
from datetime import date, timedelta

import httpx
from dotenv import dotenv_values

from .config import ENV_FILE
from .models import EngineError, Hit
from .search import WebProvider, _hits_from_json


# --- You.com ---

class YouProvider:
    URL = "https://ydc-index.io/v1/search"

    def __init__(self, api_key=None, transport=None):
        if api_key is None:
            api_key = os.environ.get("YOU_API_KEY")
            if api_key is None:
                api_key = dotenv_values(ENV_FILE).get("YOU_API_KEY")
        self._key = (api_key or "").strip()
        self._client = httpx.AsyncClient(transport=transport, trust_env=False, timeout=10)

    async def aclose(self):
        await self._client.aclose()

    async def search(self, query: str, limit: int, max_age_days: int | None) -> list[Hit]:
        if not self._key:
            raise EngineError("internal", "You.com search is not configured.")
        if limit <= 0:
            return []
        body = {"query": query, "count": min(limit, 20)}
        if max_age_days:
            today = date.today()
            start = today - timedelta(days=min(max_age_days, 36500))
            body["freshness"] = f"{start}to{today}"
        try:
            reply = await self._client.post(self.URL, json=body, headers={"X-API-Key": self._key})
            reply.raise_for_status()
            rows = reply.json()["results"]["web"]
            if not isinstance(rows, list):
                raise ValueError
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            raise EngineError("internal", "You.com search failed.") from None
        items = []
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("url"), str):
                continue
            if not row["url"].lower().startswith(("https://", "http://")):
                continue
            snippets = row.get("snippets")
            snippet = " ".join(s for s in snippets if isinstance(s, str)) if isinstance(snippets, list) else ""
            items.append({**row, "snippet": snippet or row.get("description"), "date": row.get("page_age")})
        return _hits_from_json(items, self.URL)[:limit]


# --- failover ---

class FallbackProvider:
    def __init__(self, primary: WebProvider, backup: WebProvider):
        self.primary = primary
        self.backup = backup

    async def search(self, query: str, limit: int, max_age_days: int | None) -> list[Hit]:
        try:
            # The engine grants four seconds per search; keep some for the backup.
            async with asyncio.timeout(2.5):
                return await self.primary.search(query, limit, max_age_days)
        except (EngineError, TimeoutError, httpx.TransportError):
            pass
        return await self.backup.search(query, limit, max_age_days)

    async def aclose(self):
        try:
            await self.primary.aclose()
        finally:
            await self.backup.aclose()


def with_backup(primary: WebProvider) -> WebProvider:
    """Add You.com only when its key is set. Without it, the first search keeps its full time."""
    backup = YouProvider()
    return FallbackProvider(primary, backup) if backup._key else primary
