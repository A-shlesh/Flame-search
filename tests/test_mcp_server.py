import asyncio
import json
import sys

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.memory import create_connected_server_and_client_session

from engine import mcp_server
from engine.models import CONTRACT


# --- tool calls ---


def test_agent_can_start_server_over_stdio():
    async def run():
        params = StdioServerParameters(command=sys.executable, args=["-m", "engine.mcp_server"])
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            await session.initialize()
            assert len((await session.list_tools()).tools) == 4

    asyncio.run(run())


def test_tools_forward_to_local_engine(monkeypatch):
    requests = []

    def handle(request):
        assert request.url.host == "127.0.0.1"
        assert request.url.port == 8787
        requests.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"content": "Original wording."})

    client = httpx.AsyncClient

    def local_client(**kwargs):
        assert kwargs["trust_env"] is False
        assert kwargs["follow_redirects"] is False
        return client(transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(mcp_server.httpx, "AsyncClient", local_client)
    url = "https://example.test/report"

    async def run():
        async with create_connected_server_and_client_session(mcp_server.server) as session:
            tools = await session.list_tools()
            assert {tool.name for tool in tools.tools} == {"find", "inspect", "open", "verify"}
            for name, args in [
                ("find", {"query": "report", "role": "finance", "max_age_days": 3, "search_url": url}),
                ("inspect", {"url": url}), ("open", {"url": url, "slice_id": "part"}),
                ("verify", {"url": url, "claim": "a claim"}),
            ]:
                result = await session.call_tool(name, args)
                assert not result.isError
                assert json.loads(result.content[0].text) == {"content": "Original wording."}
            assert (await session.call_tool("open", {"url": url})).isError

    asyncio.run(run())
    assert requests == [
        ("/find", {"contract": CONTRACT, "query": "report", "role": "finance",
                   "freshness": {"max_age_days": 3}, "source": {"search_url": url}}),
        ("/inspect", {"contract": CONTRACT, "url": url, "query": ""}),
        ("/open", {"contract": CONTRACT, "url": url, "slice_id": "part"}),
        ("/verify", {"url": url, "claim": "a claim"}),
    ]
