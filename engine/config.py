"""Settings from the environment and .env. Secrets are hidden from repr."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


@dataclass(frozen=True)
class Settings:
    search_provider: str = "tavily"
    tavily_api_key: str = field(default="", repr=False)
    # The contract allows 20 s; 60 s only for "designated large sources", which
    # requests do not mark. Raise this only if the organizers say how to tell.
    time_budget_s: float = 18.0

    @classmethod
    def load(cls, env_file: Path = ENV_FILE) -> "Settings":
        values = {**dotenv_values(env_file), **os.environ}
        return cls(
            search_provider=(values.get("SEARCH_PROVIDER") or "tavily").strip().lower(),
            tavily_api_key=(values.get("TAVILY_API_KEY") or "").strip(),
            time_budget_s=float(values.get("TIME_BUDGET_S") or 18.0),
        )
