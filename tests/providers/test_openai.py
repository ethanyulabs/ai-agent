import json

import httpx
import pytest

from agent_gateway.providers.base import Message, ModelCall, ToolSpec
from agent_gateway.providers.openai import OpenAIProvider


def call():
    return ModelCall(
        model="gpt-6.2-sol",
        messages=[Message(role="user", text="hello")],
        system="system",
        max_output_tokens=500,
        timeout_seconds=5,
        json_schema={"type": "object"},
        tools=[ToolSpec(name="get_weather", description="weather", parameters={"type": "object"})],
    )


def completion(text="{}", reason="stop", tool_calls=None):
    return {
        "id": "test",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-6.2-sol",
        "choices": [
            {
                "index": 0,
                "finish_reason": reason,
                "message": {"role": "assistant", "content": text, "tool_calls": tool_calls},
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
    }


@pytest.mark.anyio
async def test_r15_s2_openai_chat_completions():
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json=completion())

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        result = await OpenAIProvider("test-openai-key", http_client=http).complete(call())
    assert result.text == "{}" and result.usage.output_tokens == 6
    (request,) = requests
    assert request.url.path == "/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer test-openai-key"
    body = json.loads(request.content)
    assert body["model"] == "gpt-6.2-sol" and body["max_completion_tokens"] == 500
    assert body["messages"] == [{"role": "system", "content": "system"}, {"role": "user", "content": "hello"}]
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert body["tools"][0]["function"]["name"] == "get_weather"


@pytest.mark.anyio
async def test_openai_stream_assembles_tool_arguments_and_usage():
    from agent_gateway.providers.base import TextDelta

    def chunk(delta, finish=None):
        return {
            "id": "test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-6.2-sol",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    def respond(request):
        body = json.loads(request.content)
        assert body["stream"] and body["stream_options"] == {"include_usage": True}
        events = [
            chunk({"content": "checking"}),
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "test-weather",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":'},
                        }
                    ]
                }
            ),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"北京"}'}}]}, "tool_calls"),
            chunk({}) | {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18}},
        ]
        data = "".join(f"data: {json.dumps(item)}\n\n" for item in events) + "data: [DONE]\n\n"
        return httpx.Response(200, text=data, headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        provider = OpenAIProvider("test-openai-key", http_client=http)
        first, last = [event async for event in provider.stream(call())]
    assert first == TextDelta(text="checking")
    assert last.tool_calls[0].arguments == {"city": "北京"}
    assert last.usage.output_tokens == 6


@pytest.mark.anyio
async def test_openai_stream_error_frame_maps_server_error():
    from agent_gateway.providers.base import ProviderError

    def respond(request):
        payload = json.dumps({"error": {"type": "server_error", "message": "sensitive body"}})
        return httpx.Response(200, text=f"data: {payload}\n\n", headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        provider = OpenAIProvider("test-openai-key", http_client=http)
        with pytest.raises(ProviderError) as caught:
            await anext(provider.stream(call()))
    assert caught.value.retryable and "sensitive" not in str(caught.value)
