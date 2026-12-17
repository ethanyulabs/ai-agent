import json
from collections.abc import AsyncGenerator
from typing import Any

import anthropic
import httpx

from .base import ModelCall, ModelResult, ProviderError, TextDelta, ToolCall, Usage


def _arguments(call: ModelCall) -> dict[str, Any]:
    messages = []
    for message in call.messages:
        if message.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id,
                "content": json.dumps(message.tool_result, ensure_ascii=False),
            }
            if messages and messages[-1]["role"] == "user" and isinstance(messages[-1]["content"], list):
                messages[-1]["content"].append(block)
            else:
                messages.append({"role": "user", "content": [block]})
        elif message.role == "assistant":
            content = message._anthropic_content
            if content is None:
                content = [{"type": "text", "text": message.text}] if message.text else []
                content.extend(
                    {"type": "tool_use", "id": tool.id, "name": tool.name, "input": tool.arguments}
                    for tool in message.tool_calls
                )
            messages.append({"role": "assistant", "content": content})
        else:
            messages.append({"role": "user", "content": message.text})

    args = {
        "model": call.model,
        "max_tokens": call.max_output_tokens,
        "messages": messages,
        "timeout": call.timeout_seconds,
    }
    if call.system is not None:
        args["system"] = call.system
    if call.tools:
        args["tools"] = [
            {"name": tool.name, "description": tool.description, "input_schema": tool.parameters} for tool in call.tools
        ]
    if call.json_schema is not None:
        args["output_config"] = {"format": {"type": "json_schema", "schema": call.json_schema}}
    return args


def _result(message: anthropic.types.Message) -> ModelResult:
    if message.stop_reason not in ("end_turn", "stop_sequence", "tool_use"):
        raise ProviderError(
            "output truncated" if message.stop_reason == "max_tokens" else "model refused", retryable=False
        )
    result = ModelResult(
        text="".join(block.text for block in message.content if block.type == "text"),
        tool_calls=[
            ToolCall(id=block.id, name=block.name, arguments=block.input)
            for block in message.content
            if block.type == "tool_use"
        ],
        usage=Usage(input_tokens=message.usage.input_tokens, output_tokens=message.usage.output_tokens),
    )
    result._anthropic_content = [block.model_dump(mode="json", exclude_none=True) for block in message.content]
    return result


def _translate(error: anthropic.APIError) -> ProviderError:
    if isinstance(error, anthropic.APIStatusError):
        status = error.status_code
        if status == 200 and isinstance(error.body, dict):
            payload = error.body.get("error")
            kind = payload.get("type") if isinstance(payload, dict) else None
            retryable = kind in ("overloaded_error", "api_error", "rate_limit_error", "timeout_error")
            return ProviderError("anthropic stream error", retryable=retryable)
        return ProviderError(
            f"anthropic returned {status}", status=status, retryable=status in (408, 409, 429) or status >= 500
        )
    return ProviderError(f"anthropic {type(error).__name__}", retryable=isinstance(error, anthropic.APIConnectionError))


class AnthropicProvider:
    def __init__(self, api_key: str | None, *, timeout: float = 60, http_client: httpx.AsyncClient | None = None):
        self.client = (
            anthropic.AsyncAnthropic(
                api_key=api_key,
                max_retries=0,
                timeout=timeout,
                http_client=http_client,
            )
            if api_key
            else None
        )

    def _client(self) -> anthropic.AsyncAnthropic:
        if self.client is None:
            raise ProviderError("anthropic key not configured", code="provider_not_configured", retryable=False)
        return self.client

    async def complete(self, call: ModelCall) -> ModelResult:
        try:
            return _result(await self._client().messages.create(**_arguments(call)))
        except anthropic.APIError as error:
            raise _translate(error) from None

    async def stream(self, call: ModelCall) -> AsyncGenerator[TextDelta | ModelResult]:
        try:
            async with self._client().messages.stream(**_arguments(call)) as stream:
                async for text in stream.text_stream:
                    yield TextDelta(text=text)
                yield _result(await stream.get_final_message())
        except anthropic.APIError as error:
            raise _translate(error) from None
        except httpx.TransportError:
            raise ProviderError("anthropic stream transport failed", retryable=True) from None

    async def close(self) -> None:
        if self.client is not None:
            await self.client.close()
