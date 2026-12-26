"""Settings from the environment and .env. Secrets are hidden from repr."""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

log = logging.getLogger("engine")

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


@dataclass(frozen=True)
class Settings:
    search_provider: str = "tavily"
    tavily_api_key: str = field(default="", repr=False)
    # (key number, key), this laptop's own first, then the fallbacks. Log only the number.
    gemini_api_keys: tuple[tuple[int, str], ...] = field(default=(), repr=False)
    gemini_models: tuple[str, ...] = ()  # main model first, then the fallbacks
    elevenlabs_api_key: str = field(default="", repr=False)
    # The contract allows 20 s; 60 s only for "designated large sources", which
    # requests do not mark. Raise this only if the organizers say how to tell.
    time_budget_s: float = 18.0

    @classmethod
    def load(cls, env_file: Path = ENV_FILE) -> "Settings":
        values = {**dotenv_values(env_file), **os.environ}

        def text(name: str) -> str:
            return (values.get(name) or "").strip()

        return cls(
            search_provider=text("SEARCH_PROVIDER").lower() or "tavily",
            tavily_api_key=text("TAVILY_API_KEY"),
            gemini_api_keys=_gemini_keys(text),
            gemini_models=tuple(filter(None, map(str.strip, text("GEMINI_MODELS").split(",")))),
            elevenlabs_api_key=text("ELEVENLABS_API_KEY"),
            time_budget_s=_seconds(text("TIME_BUDGET_S")),
        )


# A wrong value is named in the log but never shown: it could be a key pasted on the wrong line.


def _gemini_keys(text: Callable[[str], str]) -> tuple[tuple[int, str], ...]:
    """Every key that is filled in, starting with the one GEMINI_KEY_NUMBER points to."""
    own = text("GEMINI_KEY_NUMBER") or "1"
    if own not in ("1", "2", "3", "4"):
        log.warning("GEMINI_KEY_NUMBER must be 1 to 4. Using 1.")
        own = "1"
    order = sorted(range(1, 5), key=lambda number: number != int(own))
    return tuple((n, key) for n in order if (key := text(f"GEMINI_API_KEY_{n}")))


def _seconds(value: str) -> float:
    try:
        seconds = float(value or 18.0)
    except ValueError:
        seconds = math.nan
    if not 0 < seconds < 60:  # also false for NaN
        log.warning("TIME_BUDGET_S must be a number of seconds under 60. Using 18.")
        return 18.0
    return seconds
