import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any

import httpx
import openai

from .base import ModelCall, ModelResult, ProviderError, TextDelta, ToolCall, Usage


def _arguments(call: ModelCall) -> dict[str, Any]:
    messages = []
    if call.system is not None:
        messages.append({"role": "system", "content": call.system})
    for message in call.messages:
        if message.role == "tool":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": message.tool_call_id,
                    "content": json.dumps(message.tool_result, ensure_ascii=False),
                }
            )
        else:
            serialized = {"role": message.role, "content": message.text}
            if message.tool_calls:
                serialized["tool_calls"] = [
                    {
                        "id": tool.id,
                        "type": "function",
                        "function": {"name": tool.name, "arguments": json.dumps(tool.arguments, ensure_ascii=False)},
                    }
                    for tool in message.tool_calls
                ]
            messages.append(serialized)
    args = {
        "model": call.model,
        "messages": messages,
        "max_completion_tokens": call.max_output_tokens,
        "timeout": call.timeout_seconds,
    }
    if call.tools:
        args["tools"] = [{"type": "function", "function": tool.model_dump()} for tool in call.tools]
    if call.json_schema is not None:
        args["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "gateway_output",
                "strict": True,
                "schema": call.json_schema,
            },
        }
    return args


def _tool_call(identifier: str, name: str, arguments: str) -> ToolCall:
    try:
        data = json.loads(arguments)
        if not isinstance(data, dict) or not identifier or not name:
            raise ValueError("invalid tool call")
    except ValueError:
        raise ProviderError("invalid tool call", retryable=False) from None
    return ToolCall(id=identifier, name=name, arguments=data)


def _check_finish(reason: str | None, refusal: str | None) -> None:
    if refusal or reason not in ("stop", "tool_calls"):
        raise ProviderError("output truncated" if reason == "length" else "model did not complete", retryable=False)


def _usage(usage: openai.types.CompletionUsage | None) -> Usage:
    if usage is None:
        return Usage()
    return Usage(input_tokens=usage.prompt_tokens, output_tokens=usage.completion_tokens)


def _translate(error: openai.APIError) -> ProviderError:
    if isinstance(error, openai.APIStatusError):
        status = error.status_code
        return ProviderError(
            f"openai returned {status}", status=status, retryable=status in (408, 409, 429) or status >= 500
        )
    if isinstance(error, openai.APIConnectionError):
        return ProviderError(f"openai {type(error).__name__}", retryable=True)
    payload = error.body
    classifications = ("server_error", "rate_limit_exceeded", "rate_limit_error", "overloaded_error", "timeout")
    retryable = isinstance(payload, dict) and (
        payload.get("type") in classifications or payload.get("code") in classifications
    )
    return ProviderError("openai stream error", retryable=retryable)


@dataclass
class ToolFragments:
    identifier: str = ""
    name: str = ""
    arguments: str = ""


class OpenAIProvider:
    def __init__(self, api_key: str | None, *, timeout: float = 60, http_client: httpx.AsyncClient | None = None):
        self.client = (
            openai.AsyncOpenAI(
                api_key=api_key,
                timeout=timeout,
                max_retries=0,
                http_client=http_client,
            )
            if api_key
            else None
        )

    def _client(self) -> openai.AsyncOpenAI:
        if self.client is None:
            raise ProviderError("openai key not configured", code="provider_not_configured", retryable=False)
        return self.client

    async def complete(self, call: ModelCall) -> ModelResult:
        try:
            response = await self._client().chat.completions.create(**_arguments(call))
        except openai.APIError as error:
            raise _translate(error) from None
        if not response.choices:
            raise ProviderError("empty response", retryable=False)
        choice = response.choices[0]
        message = choice.message
        _check_finish(choice.finish_reason, message.refusal)
        return ModelResult(
            text=message.content or "",
            usage=_usage(response.usage),
            tool_calls=[
                _tool_call(tool.id, tool.function.name, tool.function.arguments)
                for tool in message.tool_calls or []
                if tool.type == "function"
            ],
        )

    async def stream(self, call: ModelCall) -> AsyncGenerator[TextDelta | ModelResult]:
        text = []
        tools: dict[int, ToolFragments] = {}
        usage = Usage()
        finish = None
        try:
            stream = await self._client().chat.completions.create(
                **_arguments(call),
                stream=True,
                stream_options={"include_usage": True},
            )
            async with stream:
                async for chunk in stream:
                    if chunk.usage is not None:
                        usage = _usage(chunk.usage)
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    delta = choice.delta
                    if delta.refusal:
                        raise ProviderError("model refused", retryable=False)
                    if choice.finish_reason:
                        finish = choice.finish_reason
                    if delta.content:
                        text.append(delta.content)
                        yield TextDelta(text=delta.content)
                    for tool in delta.tool_calls or []:
                        parts = tools.setdefault(tool.index, ToolFragments())
                        parts.identifier += tool.id or ""
                        if tool.function is not None:
                            parts.name += tool.function.name or ""
                            parts.arguments += tool.function.arguments or ""
        except openai.APIError as error:
            raise _translate(error) from None
        if finish is None:
            raise ProviderError("stream ended without result", retryable=True)
        _check_finish(finish, None)
        yield ModelResult(
            text="".join(text),
            usage=usage,
            tool_calls=[
                _tool_call(parts.identifier, parts.name, parts.arguments) for _, parts in sorted(tools.items())
            ],
        )

    async def close(self) -> None:
        if self.client is not None:
            await self.client.close()
