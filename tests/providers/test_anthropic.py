import json

import httpx
import pytest

from agent_gateway.providers.anthropic import AnthropicProvider
from agent_gateway.providers.base import Message, ModelCall, ProviderError


def call():
    return ModelCall(
        model="claude-opus-5-5",
        messages=[Message(role="user", text="hello")],
        system="system",
        max_output_tokens=500,
        timeout_seconds=5,
        json_schema={"type": "object"},
    )


def message(content, stop_reason="end_turn"):
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 11, "output_tokens": 7},
    }


@pytest.mark.anyio
async def test_r15_s1_anthropic_messages():
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json=message([{"type": "text", "text": "{}"}]))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        result = await AnthropicProvider("test-anthropic-key", http_client=http).complete(call())
    assert result.text == "{}" and result.usage.input_tokens == 11
    (request,) = requests
    assert request.url.path == "/v1/messages"
    assert request.headers["x-api-key"] == "test-anthropic-key"
    body = json.loads(request.content)
    assert body["model"] == "claude-opus-5-5" and body["max_tokens"] == 500
    assert body["system"] == "system" and body["messages"] == [{"role": "user", "content": "hello"}]
    assert body["output_config"]["format"] == {"type": "json_schema", "schema": {"type": "object"}}
    assert not {"temperature", "top_p", "thinking", "tool_choice"} & body.keys()


@pytest.mark.anyio
@pytest.mark.parametrize(("status", "retryable"), [(429, True), (408, True), (409, True), (503, True), (400, False)])
async def test_r15_s3_upstream_error_mapping(status, retryable):
    seen = []

    def respond(request):
        seen.append(request)
        return httpx.Response(status, json={"error": {"message": "sensitive body"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        with pytest.raises(ProviderError) as caught:
            await AnthropicProvider("test-anthropic-key", http_client=http).complete(call())
    assert caught.value.retryable is retryable and caught.value.status == status
    assert "sensitive" not in str(caught.value) and len(seen) == 1


def test_r15_s4_missing_key_uses_fallback(gateway):
    from agent_gateway.config.models import AgentConfig
    from agent_gateway.providers.base import ModelResult

    g = gateway([ModelResult(text="backup")])
    g.deps.providers["anthropic"] = AnthropicProvider(None)
    g.deps.registry.models["m-primary"].provider = "anthropic"
    r = g.run()
    assert r.status_code == 200 and r.json()["output"] == "backup"
    assert g.client.get(f"/v1/traces/{r.headers['X-Trace-Id']}").json()["attempts"] == 1
    g.deps.registry.agents["solo"] = AgentConfig(model="m-primary")
    r = g.run(agent="solo")
    assert r.status_code == 502 and r.json()["code"] == "provider_not_configured"
    assert g.client.get(f"/v1/traces/{r.headers['X-Trace-Id']}").json()["attempts"] == 0


@pytest.mark.anyio
async def test_anthropic_stream_uses_sdk_final_message():
    from agent_gateway.providers.base import ModelResult, TextDelta

    events = [
        {"type": "message_start", "message": message([], None)},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "{}"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 9}},
        {"type": "message_stop"},
    ]

    def respond(request):
        assert json.loads(request.content)["stream"] is True
        body = "".join(f"event: {item['type']}\ndata: {json.dumps(item)}\n\n" for item in events)
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        provider = AnthropicProvider("test-anthropic-key", http_client=http)
        first, last = [event async for event in provider.stream(call())]
    assert isinstance(first, TextDelta) and first.text == "{}"
    assert isinstance(last, ModelResult) and last.usage.output_tokens == 9


def test_anthropic_replays_thinking_and_groups_tool_results(gateway):
    thinking = {"type": "thinking", "thinking": "internal", "signature": "test-signature"}
    raw = [thinking] + [
        {"type": "tool_use", "id": identifier, "name": "get_weather", "input": {"city": "北京"}}
        for identifier in ("test-a", "test-b")
    ]
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        requests.append(payload)
        result = message(raw, "tool_use") if len(requests) == 1 else message([{"type": "text", "text": "晴"}])
        return httpx.Response(200, json=result)

    g = gateway()
    http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    provider = AnthropicProvider("test-anthropic-key", http_client=http)
    g.deps.providers["anthropic"] = provider
    g.deps.registry.models["m-primary"].provider = "anthropic"
    g.deps.registry.agents["assistant"].tools = ["get_weather"]
    with g.client:
        r = g.run()
        g.client.portal.call(http.aclose)
    assert r.status_code == 200 and r.json()["output"] == "晴"
    messages = requests[1]["messages"]
    assert messages[1] == {"role": "assistant", "content": raw}
    assert [item["tool_use_id"] for item in messages[2]["content"]] == ["test-a", "test-b"]


@pytest.mark.anyio
@pytest.mark.parametrize("failure_kind", ["read_timeout", "overload", "invalid_request"])
async def test_r9_s5_anthropic_stream_errors_are_classified(failure_kind):
    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            raise httpx.ReadTimeout("sensitive exception")
            yield b""

    def respond(request):
        if failure_kind == "read_timeout":
            return httpx.Response(200, stream=BrokenStream(), headers={"content-type": "text/event-stream"})
        kind = "overloaded_error" if failure_kind == "overload" else "invalid_request_error"
        data = json.dumps({"type": "error", "error": {"type": kind, "message": "sensitive body"}})
        return httpx.Response(
            200, text=f"event: error\ndata: {data}\n\n", headers={"content-type": "text/event-stream"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        provider = AnthropicProvider("test-anthropic-key", http_client=http)
        with pytest.raises(ProviderError) as caught:
            await anext(provider.stream(call()))
    assert caught.value.retryable is (failure_kind != "invalid_request")
    assert "sensitive" not in str(caught.value)


@pytest.mark.anyio
async def test_r9_s2_anthropic_read_error_after_text_remains_an_upstream_error():
    from agent_gateway.providers.base import TextDelta

    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for item in [
                {"type": "message_start", "message": message([], None)},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "partial"}},
            ]:
                yield f"event: {item['type']}\ndata: {json.dumps(item)}\n\n".encode()
            raise httpx.RemoteProtocolError("sensitive exception")

    def respond(request):
        return httpx.Response(200, stream=BrokenStream(), headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        provider = AnthropicProvider("test-anthropic-key", http_client=http)
        events = provider.stream(call())
        assert await anext(events) == TextDelta(text="partial")
        with pytest.raises(ProviderError) as caught:
            await anext(events)
    assert caught.value.retryable and "sensitive" not in str(caught.value)
