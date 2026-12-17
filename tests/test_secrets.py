import logging

import httpx
import pytest

from agent_gateway.providers.anthropic import AnthropicProvider
from agent_gateway.providers.base import ProviderError
from agent_gateway.providers.openai import OpenAIProvider


def test_gateway_and_adapters_do_not_leak_credentials(gateway, caplog):
    caplog.set_level(logging.INFO)
    marker = "MARKER"
    token, anthropic_key, openai_key = [f"{prefix}-{marker}-{n}" for n, prefix in enumerate(("tok", "key", "key"), 1)]
    registry = gateway().deps.registry
    registry.models["m-primary"].provider = "anthropic"
    registry.models["m-backup"].provider = "openai"
    succeeded = True

    def upstream(request):
        if succeeded:
            return httpx.Response(
                200,
                json={
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "model": "primary",
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            )
        return httpx.Response(500, json={"error": {"message": f"{token} {anthropic_key} {openai_key}"}})

    http_a = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    http_b = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    primary = AnthropicProvider(anthropic_key, http_client=http_a)
    backup = OpenAIProvider(openai_key, http_client=http_b)
    g = gateway(registry=registry, providers={"anthropic": primary, "openai": backup})
    from agent_gateway.config import Settings

    g.deps.settings = Settings((token,))
    g.client.headers["Authorization"] = f"Bearer {token}"
    with g.client:
        success = g.run()
        succeeded = False
        failure = g.run()
        assert success.status_code == 200 and failure.status_code == 502

        from agent_gateway.providers.base import Message, ModelCall

        call = ModelCall(
            model="primary",
            system=None,
            messages=[Message(role="user", text="hi")],
            max_output_tokens=10,
            timeout_seconds=2,
        )
        for adapter in (primary, backup):
            with pytest.raises(ProviderError) as caught:
                g.client.portal.call(adapter.complete, call)
            assert marker not in str(caught.value)
        g.client.portal.call(http_a.aclose)
        g.client.portal.call(http_b.aclose)
    records = [model.model_dump_json() for model in (*g.deps.store.runs.values(), *g.deps.store.traces.values())]
    assert marker not in "\n".join([caplog.text, success.text, failure.text, *records])


def test_r12_s1_production_emits_one_run_log():
    import os
    import subprocess
    import sys

    script = """
from fastapi.testclient import TestClient
from agent_gateway.main import app
with TestClient(app) as client:
    response = client.post('/v1/runs', headers={'Authorization': 'Bearer tok-a'},
                           json={'model': 'opus', 'input': 'test'})
    assert response.status_code == 502
"""
    env = {
        key: value for key, value in os.environ.items()
        if key not in {"ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MODELS_CONFIG", "ANTHROPIC_LOG", "OPENAI_LOG"}
    }
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True,
        env=env | {"GATEWAY_TOKENS": "tok-a", "DATABASE_URL": "memory://"},
    )
    lines = [line for line in result.stderr.splitlines() if "run_id=run_" in line]
    assert len(lines) == 1
    assert all(field in lines[0] for field in ("trace_id=trace_", "model=opus", "status=failed", "latency_ms="))


def test_r15_s3_sdk_debug_logs_do_not_expose_echoed_credentials(monkeypatch, caplog):
    from fastapi.testclient import TestClient

    from agent_gateway.providers.base import Message, ModelCall

    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="anthropic")
    marker = "test-auth-header-MARKER"

    def respond(request):
        return httpx.Response(
            429, headers={"x-echo": request.headers["x-api-key"]}, json={"error": {"message": "rate limit"}},
        )

    monkeypatch.setenv("GATEWAY_TOKENS", "tok-a")
    monkeypatch.setenv("DATABASE_URL", "memory://")
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MODELS_CONFIG"):
        monkeypatch.delenv(name, raising=False)

    from agent_gateway.main import production_app

    with TestClient(production_app()) as client:
        async def attempt():
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
                provider = AnthropicProvider(marker, http_client=http)
                with pytest.raises(ProviderError) as caught:
                    await provider.complete(ModelCall(
                        model="primary", system=None, messages=[Message(role="user", text="hi")],
                        max_output_tokens=10, timeout_seconds=2,
                    ))
                assert caught.value.retryable

        client.portal.call(attempt)
    assert marker not in caplog.text
