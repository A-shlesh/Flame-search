"""Expose the local search engine to MCP clients over stdio."""

import httpx
from mcp.server.fastmcp import FastMCP

from .models import CONTRACT

server = FastMCP("agent-search")


# --- local engine ---


async def _post(route, payload):
    async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=60) as client:
        response = await client.post(f"http://127.0.0.1:8787/{route}", json=payload)
        response.raise_for_status()
        return response.json()


# --- tools ---


@server.tool()
async def find(query: str, role: str | None = None, max_age_days: int | None = None,
               search_url: str | None = None) -> dict:
    """Find ranked sources, optionally scoped to a role, age limit or search site."""
    return await _post("find", {
        "contract": CONTRACT, "query": query, "role": role,
        "freshness": {"max_age_days": max_age_days} if max_age_days is not None else None,
        "source": {"search_url": search_url} if search_url else None,
    })


@server.tool()
async def inspect(url: str, query: str = "") -> dict:
    """List page sections and their slice IDs, ranked for the query."""
    return await _post("inspect", {"contract": CONTRACT, "url": url, "query": query})


@server.tool(name="open")
async def open_slice(url: str, slice_id: str) -> dict:
    """Read the source text for a slice ID returned by inspect."""
    return await _post("open", {"contract": CONTRACT, "url": url, "slice_id": slice_id})


@server.tool()
async def verify(url: str, claim: str) -> dict:
    """Check whether the source supports a claim and return the engine's evidence."""
    return await _post("verify", {"url": url, "claim": claim})


if __name__ == "__main__":
    server.run(transport="stdio")
