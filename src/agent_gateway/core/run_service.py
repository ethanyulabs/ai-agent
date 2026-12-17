import logging
from asyncio import CancelledError, Event, Lock
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from anyio import CancelScope

from agent_gateway.api.schemas import ErrorBody, RunRecord, RunRequest, RunResponse, RunStatus, StreamEvent
from agent_gateway.config.models import GatewayConfig
from agent_gateway.core.agent_loop import AgentLoop, LoopEvent, RunCancelled
from agent_gateway.core.errors import GatewayError
from agent_gateway.core.output_format import validate_output
from agent_gateway.core.templates import render_template
from agent_gateway.core.tracing import TraceRecorder
from agent_gateway.providers.base import Provider
from agent_gateway.store.base import AtomicRunStore, Store

logger = logging.getLogger(__name__)


class Clock(Protocol):
    def now(self) -> datetime: ...

    def monotonic(self) -> float: ...


@dataclass
class RunContext:
    run: RunRecord
    request: RunRequest
    recorder: TraceRecorder
    start: float
    signal: Event = field(default_factory=Event)
    state_lock: Lock = field(default_factory=Lock)


class RunService:
    def __init__(
        self, registry: GatewayConfig, providers: dict[str, Provider], store: Store, clock: Clock,
        sleep: Callable[[float], Awaitable[None]], new_id: Callable[[str], str],
    ):
        self.registry = registry
        self.store = store
        self.clock = clock
        self.new_id = new_id
        self.loop = AgentLoop(registry, providers, sleep)
        self.active: dict[str, RunContext] = {}

    async def _prepare(self, request: RunRequest) -> RunContext:
        start = self.clock.monotonic()
        agent = self.registry.agents.get(request.agent)
        if agent is None:
            raise GatewayError(404, "agent_not_found", "agent not found")
        template = None
        if request.template is not None:
            template, prompt = await render_template(self.store, request.template)
            request = request.model_copy(update={"prompt": prompt, "template": None})
        run = RunRecord(
            run_id=self.new_id("run"), trace_id=self.new_id("trace"), agent=request.agent,
            status="running", output=None, error=None,
            template_name=template.name if template else None, template_version=template.version if template else None,
            created_at=self.clock.now().isoformat(), finished_at=None,
        )
        context = RunContext(run, request, TraceRecorder(agent.model), start)
        self.active[run.run_id] = context
        try:
            await self.store.insert_run(run)
        except BaseException:
            self.active.pop(run.run_id, None)
            raise
        return context

    async def cancel_run(self, run_id: str) -> RunRecord:
        context = self.active.get(run_id)
        if context is None:
            run = await self._get_run(run_id)
            if run.status == "running":
                await self.store.finish_run(run_id, "cancelled", None, None, self.clock.now())
                run = await self._get_run(run_id)
        else:
            with CancelScope(shield=True):
                async with context.state_lock:
                    run = await self._get_run(run_id)
                    if run.status == "running":
                        status = await self.store.mark_run_cancelling(run_id)
                        if status == "cancelling":
                            context.signal.set()
                        run = await self._get_run(run_id)
        if run.status in ("succeeded", "failed"):
            raise GatewayError(409, "run_not_cancellable", "run has already finished")
        return run

    async def _get_run(self, run_id: str) -> RunRecord:
        run = await self.store.get_run(run_id)
        if run is None:
            raise GatewayError(404, "run_not_found", "run not found")
        return run

    @staticmethod
    def _cancel_error(run: RunRecord) -> GatewayError:
        return GatewayError(409, "run_cancelled", "run was cancelled", run_id=run.run_id, trace_id=run.trace_id)

    async def create_run(self, caller: str, request: RunRequest) -> RunResponse:
        context = await self._prepare(request)
        async for item in self._execute(context):
            if isinstance(item, RunResponse):
                return item
        raise RuntimeError("run ended without a result")

    async def stream_run(self, caller: str, request: RunRequest) -> tuple[str, str, AsyncGenerator[StreamEvent]]:
        context = await self._prepare(request)
        return context.run.run_id, context.run.trace_id, self._stream_events(context)

    async def _stream_events(self, context: RunContext) -> AsyncGenerator[StreamEvent]:
        run = context.run
        started = StreamEvent(
            run_id=run.run_id, seq_id=1, event="run.start",
            data={"agent": run.agent, "model": context.recorder.model, "trace_id": run.trace_id},
        )
        seq = 1
        cancelling_sent = False
        async with aclosing(self._execute(context)) as events:
            try:
                # 先挂起执行生成器，使连接关闭时即使只有 started 也能收尾。
                await anext(events)
                yield started
                async for item in events:
                    seq += 1
                    if isinstance(item, LoopEvent):
                        if item.event == "run.cancelling":
                            cancelling_sent = True
                        yield StreamEvent(run_id=run.run_id, seq_id=seq, event=item.event, data=item.data)
                    elif isinstance(item, RunResponse):
                        yield StreamEvent(run_id=run.run_id, seq_id=seq, event="run.complete",
                                          data=item.model_dump(exclude={"run_id"}))
            except GatewayError as error:
                if error.code == "run_cancelled":
                    if not cancelling_sent:
                        seq += 1
                        yield StreamEvent(run_id=run.run_id, seq_id=seq, event="run.cancelling", data={})
                    yield StreamEvent(run_id=run.run_id, seq_id=seq + 1, event="run.cancel",
                                      data={"status": "cancelled", "trace_id": run.trace_id})
                else:
                    yield StreamEvent(run_id=run.run_id, seq_id=seq + 1, event="run.fail", data={
                        "status": "failed", "code": error.code, "message": str(error), "trace_id": run.trace_id,
                    })

    async def _execute(self, context: RunContext) -> AsyncGenerator[LoopEvent | RunResponse | None]:
        run = context.run
        try:
            yield None
            async with aclosing(self.loop.run(context.request, context.recorder, context.signal)) as events:
                async for item in events:
                    if isinstance(item, LoopEvent):
                        yield item
                    else:
                        result = item
            validate_output(result.text, context.request.output_schema)
        except RunCancelled:
            await self._finish(context, "cancelled")
            raise self._cancel_error(run) from None
        except (CancelledError, GeneratorExit):
            with CancelScope(shield=True):
                if context.request.stream:
                    await self.cancel_run(run.run_id)
                    await self._finish(context, "cancelled")
                else:
                    await self._finish(context, "failed", error=ErrorBody(
                        code="upstream_error", message="client disconnected",
                    ))
            raise
        except Exception as error:
            if not isinstance(error, GatewayError):
                logger.error("run_id=%s unexpected_error=%s", run.run_id, type(error).__name__)
                error = GatewayError(500, "internal_error", "internal error")
            status = await self._finish(context, "failed", error=ErrorBody(code=error.code, message=str(error)))
            if status == "cancelled":
                raise self._cancel_error(run) from None
            raise GatewayError(
                error.status, error.code, str(error), run_id=run.run_id, trace_id=run.trace_id,
            ) from None
        status = await self._finish(context, "succeeded", output=result.text)
        if status == "cancelled":
            raise self._cancel_error(run)
        yield RunResponse(run_id=run.run_id, trace_id=run.trace_id, status="succeeded", output=result.text)

    async def _finish(
        self, context: RunContext, status: RunStatus, *, output: str | None = None, error: ErrorBody | None = None,
    ) -> RunStatus:
        run = context.run
        with CancelScope(shield=True):
            async with context.state_lock:
                if context.signal.is_set():
                    status, output, error = "cancelled", None, None
                latency = round((self.clock.monotonic() - context.start) * 1000)
                trace = context.recorder.snapshot(run, status, latency)
                finished_at = self.clock.now()
                try:
                    if isinstance(self.store, AtomicRunStore):
                        await self.store.finish_run_with_trace(trace, output, error, finished_at)
                    else:
                        await self.store.finish_run(run.run_id, status, output, error, finished_at)
                        await self.store.insert_trace(trace)
                finally:
                    self.active.pop(run.run_id, None)
                logger.info("run_id=%s trace_id=%s agent=%s status=%s latency_ms=%d",
                            run.run_id, run.trace_id, run.agent, status, latency)
        return status
