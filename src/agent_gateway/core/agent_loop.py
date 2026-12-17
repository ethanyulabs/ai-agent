from asyncio import FIRST_COMPLETED, Event, create_task, ensure_future, gather, get_running_loop, timeout_at, wait
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, Literal

from anyio import CancelScope

from agent_gateway import tools
from agent_gateway.api.schemas import RunRequest
from agent_gateway.config.models import AgentConfig, GatewayConfig
from agent_gateway.core.errors import GatewayError
from agent_gateway.core.tracing import TraceRecorder
from agent_gateway.providers.base import Message, ModelCall, ModelResult, Provider, ProviderError, TextDelta


class RunCancelled(Exception):
    pass


def check_cancel(signal: Event) -> None:
    if signal.is_set():
        raise RunCancelled


async def until_cancelled[T](operation: Awaitable[T], signal: Event) -> T:
    work = ensure_future(operation)
    stop = create_task(signal.wait())
    try:
        await wait((work, stop), return_when=FIRST_COMPLETED)
        check_cancel(signal)
        return work.result()
    finally:
        for task in (work, stop):
            if not task.done():
                task.cancel()
        with CancelScope(shield=True):
            await gather(work, stop, return_exceptions=True)


async def next_delta[T](stream: AsyncIterator[T], signal: Event, deadline: float) -> T | None:
    check_cancel(signal)
    item = None
    # 驱动迭代器的任务保持不变，SDK 可能在迭代期间持有取消作用域。
    with CancelScope() as scope:
        async def watch() -> None:
            await signal.wait()
            scope.cancel()

        watcher = create_task(watch())
        try:
            async with timeout_at(deadline):
                item = await anext(stream, None)
        finally:
            watcher.cancel()
            with CancelScope(shield=True):
                await gather(watcher, return_exceptions=True)
    check_cancel(signal)
    return item


@dataclass
class LoopEvent:
    event: Literal["run.cancelling", "model.start", "model.delta", "model.end", "tool.start", "tool.end"]
    data: dict[str, Any]


class AgentLoop:
    def __init__(
        self,
        config: GatewayConfig,
        providers: dict[str, Provider],
        sleep: Callable[[float], Awaitable[None]],
    ):
        self.config = config
        self.providers = providers
        self.sleep = sleep

    async def run(
        self, request: RunRequest, recorder: TraceRecorder, signal: Event,
    ) -> AsyncIterator[LoopEvent | ModelResult]:
        agent = self.config.agents[request.agent]
        messages = [Message(role="user", text=request.input)]
        for round_number in range(1, self.config.max_rounds + 1):
            async with aclosing(self._call_model(agent, request, messages, recorder, round_number, signal)) as stream:
                async for item in stream:
                    if isinstance(item, LoopEvent):
                        yield item
                    else:
                        result = item

            check_cancel(signal)
            if not result.tool_calls:
                yield result
                return
            if round_number == self.config.max_rounds:
                break
            assistant = Message(role="assistant", text=result.text, tool_calls=result.tool_calls)
            assistant._anthropic_content = result._anthropic_content
            messages.append(assistant)
            for call in result.tool_calls:
                check_cancel(signal)
                # 同步的模拟工具一次完成，随后成对发布事件。
                data = tools.call(call.name, call.arguments, agent.tools)
                messages.append(Message(role="tool", tool_call_id=call.id, tool_result=data))
                yield LoopEvent("tool.start", {"name": call.name, "arguments": call.arguments})
                yield LoopEvent("tool.end", {"name": call.name, "result": data})
        raise GatewayError(502, "loop_limit_exceeded", "model tool loop limit exceeded")

    async def _call_model(
        self,
        agent: AgentConfig,
        request: RunRequest,
        messages: list[Message],
        recorder: TraceRecorder,
        round_number: int,
        signal: Event,
    ) -> AsyncIterator[LoopEvent | ModelResult]:
        while True:
            attempt_stream = self._attempt_model(agent, request, messages, recorder, round_number, signal)
            async with aclosing(attempt_stream) as stream:
                async for item in stream:
                    yield item
                    if isinstance(item, ModelResult):
                        return
            if agent.fallback_model is None or recorder.fallback_used:
                if recorder.provider_missing:
                    raise GatewayError(502, "provider_not_configured", "upstream provider is not configured")
                raise GatewayError(
                    502,
                    "upstream_unavailable",
                    f"upstream unavailable after {recorder.attempts} attempts",
                )
            recorder.model = agent.fallback_model
            recorder.fallback_used = True

    async def _attempt_model(
        self,
        agent: AgentConfig,
        request: RunRequest,
        messages: list[Message],
        recorder: TraceRecorder,
        round_number: int,
        signal: Event,
    ) -> AsyncIterator[LoopEvent | ModelResult]:
        retry = self.config.retry
        model = self.config.models[recorder.model]
        call = ModelCall(
            model=model.upstream_model,
            system=request.prompt,
            messages=messages,
            tools=tools.specs(agent.tools),
            json_schema=request.output_schema,
            max_output_tokens=model.max_output_tokens,
            timeout_seconds=retry.timeout_seconds,
        )
        provider = self.providers[model.provider]
        recorder.provider_missing = False
        for attempt in range(retry.max_attempts):
            check_cancel(signal)
            if attempt:
                await until_cancelled(self.sleep(retry.backoff_base_ms * 2 ** (attempt - 1) / 1000), signal)
            attempt_data = {"model": recorder.model, "round": round_number, "attempt": attempt + 1}
            yield LoopEvent("model.start", attempt_data)
            emitted_text = False
            deadline = get_running_loop().time() + call.timeout_seconds
            try:
                check_cancel(signal)
                recorder.attempts += 1
                previous_model = recorder.last_called_model
                recorder.last_called_model = recorder.model
                if request.stream:
                    stream = provider.stream(call)
                    try:
                        while True:
                            item = await next_delta(stream, signal, deadline)
                            if isinstance(item, TextDelta):
                                emitted_text = True
                                yield LoopEvent("model.delta", {"text": item.text})
                            elif isinstance(item, ModelResult):
                                result = item
                                break
                            else:
                                raise ProviderError("stream ended without result", retryable=True)
                    finally:
                        close = getattr(stream, "aclose", None)
                        if close is not None:
                            with CancelScope(shield=True):
                                await close()
                else:
                    async with timeout_at(deadline):
                        result = await until_cancelled(provider.complete(call), signal)
            except RunCancelled:
                yield LoopEvent("run.cancelling", {})
                yield LoopEvent("model.end", attempt_data | {
                    "status": "cancelled", "input_tokens": 0, "output_tokens": 0, "error_code": None,
                })
                raise
            except (ProviderError, TimeoutError) as error:
                yield LoopEvent("model.end", attempt_data | {
                    "status": "failed", "input_tokens": 0, "output_tokens": 0,
                    "error_code": error.code if isinstance(error, ProviderError) else "upstream_error",
                })
                if isinstance(error, ProviderError):
                    if error.code == "provider_not_configured" and not emitted_text:
                        recorder.attempts -= 1
                        recorder.last_called_model = previous_model
                        recorder.provider_missing = True
                        return
                    retryable = error.retryable
                else:
                    retryable = True
                if emitted_text or not retryable:
                    raise GatewayError(502, "upstream_error", "upstream request failed") from None
            except Exception:
                yield LoopEvent("model.end", attempt_data | {
                    "status": "failed", "input_tokens": 0, "output_tokens": 0, "error_code": "internal_error",
                })
                raise
            else:
                recorder.record_usage(model, result.usage)
                yield LoopEvent("model.end", attempt_data | {
                    "status": "succeeded", "input_tokens": result.usage.input_tokens,
                    "output_tokens": result.usage.output_tokens, "error_code": None,
                })
                yield result
                return
