"""Exercise Gemini responses without credentials or network access."""

import asyncio

import httpx
import pytest

from engine import ai
from engine.config import Settings


@pytest.fixture
def provider(monkeypatch):
    ai._answers.clear()
    ai._rest_until.clear()
    client = httpx.AsyncClient

    def install(handler, keys=((1, "first"), (2, "second")), models=("light", "backup")):
        settings = Settings(gemini_api_keys=keys, gemini_models=models)
        monkeypatch.setattr(ai.Settings, "load", lambda: settings)
        monkeypatch.setattr(ai.httpx, "AsyncClient", lambda: client(transport=httpx.MockTransport(handler)))

    return install


def ask(task="test", timeout=5):
    return asyncio.run(ai.ask_json(task, "public data", {"type": "object"}, timeout))


def reply(content='{"value": 1}'):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


@pytest.mark.parametrize("status", [401, 403, 429])
def test_key_rotation_cooldown_and_answer_cache(provider, status):
    calls = []

    def handler(request):
        calls.append(request.headers["Authorization"])
        return httpx.Response(status) if len(calls) == 1 else reply()

    provider(handler)
    ask()["value"] = 99
    assert ask() == {"value": 1}
    assert ask("another task") == {"value": 1}
    assert calls == ["Bearer first", "Bearer second", "Bearer second"]


@pytest.mark.parametrize("slow", [True, False])
def test_switch_models_with_same_key(provider, slow):
    import json

    calls = []

    async def handler(request):
        calls.append((json.loads(request.content)["model"], request.headers["Authorization"]))
        if len(calls) == 1:
            if slow:
                await asyncio.sleep(1)
            return httpx.Response(503)
        return reply()

    provider(handler)
    assert ask(timeout=0.3) == {"value": 1}
    assert calls == [("light", "Bearer first"), ("backup", "Bearer first")]


@pytest.mark.parametrize("content", ["invalid", "[]", "null"])
def test_invalid_answers_can_be_retried(provider, content):
    replies = iter([reply(content), reply()])
    provider(lambda _: next(replies))
    assert ask() is None
    assert ask() == {"value": 1}


def test_no_keys_or_time(provider):
    calls = []
    provider(calls.append, keys=())
    assert ask() is None
    provider(calls.append)
    assert ask(timeout=0) is None
    assert calls == []


def test_shared_deadline_cancels_last_model(provider):
    import time

    calls = []

    async def handler(request):
        calls.append(request)
        await asyncio.sleep(2)
        return reply()

    provider(handler)
    started = time.monotonic()
    assert ask(timeout=0.3) is None
    assert len(calls) == 2 and time.monotonic() - started < 1


def test_provider_error_body_is_never_logged(provider, caplog):
    provider(lambda _: httpx.Response(400, text="public data Bearer first"))
    assert ask() is None
    assert "public data" not in caplog.text and "Bearer first" not in caplog.text
