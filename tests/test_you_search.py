import asyncio
import json

import httpx
import pytest

from engine.search import TavilyProvider
from engine.you_search import FallbackProvider, YouProvider, with_backup


@pytest.mark.parametrize("status", [200, 401, 429, 432, 503, None])
def test_failover(status):
    calls = []

    def primary(request):
        if status is None:
            raise httpx.ReadTimeout("timeout")
        return httpx.Response(status, json={"results": []})

    def backup(request):
        calls.append(request)
        assert request.headers["X-API-Key"] == "test"
        body = json.loads(request.content)
        assert body["query"] == "example" and body["count"] == 2 and "to" in body["freshness"]
        return httpx.Response(200, json={"results": {"web": [
            {"url": "https://example.org/", "snippets": ["one", "two"], "page_age": "2020-01-02"}
        ]}})

    async def run():
        provider = FallbackProvider(TavilyProvider("test", httpx.MockTransport(primary)),
                                    YouProvider("test", httpx.MockTransport(backup)))
        try:
            hits = await provider.search("example", 2, 7)
            if status == 200:
                assert hits == [] and not calls
            else:
                assert len(calls) == 1 and hits[0].snippet == "one two" and hits[0].date == "2020-01-02"
        finally:
            await provider.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("reply", [httpx.Response(403, text="sensitive upstream detail"),
                                   httpx.Response(200, json={"results": {"web": None}})])
def test_backup_errors_are_safe(reply):
    from engine.models import EngineError

    async def run():
        provider = YouProvider("test-secret", httpx.MockTransport(lambda request: reply))
        try:
            with pytest.raises(EngineError, match=r"^You.com search failed\.$"):
                await provider.search("example", 1, None)
        finally:
            await provider.aclose()

    asyncio.run(run())


def test_backup_is_added_only_with_a_key(monkeypatch):
    primary = TavilyProvider("test")
    monkeypatch.setenv("YOU_API_KEY", "")
    assert with_backup(primary) is primary
    monkeypatch.setenv("YOU_API_KEY", "test")
    assert isinstance(with_backup(primary), FallbackProvider)
