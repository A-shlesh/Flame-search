"""Stand-in for the AI layer (Owner 3 replaces this file).

    answer = await ask_json("rerank", prompt, schema)   # None means: use the normal rules

The prompt must mark page text as data, and must never hold account details or pages that
were opened with a login.
"""

from __future__ import annotations


async def ask_json(task: str, prompt: str, schema: dict, timeout_s: float = 5.0) -> dict | None:
    """Never raises. Returns None when AI is off, slow or out of quota."""
    return None
