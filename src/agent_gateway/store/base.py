from datetime import datetime
from typing import Protocol, runtime_checkable

from agent_gateway.api.schemas import ErrorBody, RunRecord, RunStatus, TemplateVersion, Trace


class Store(Protocol):
    async def insert_run(self, run: RunRecord) -> None: ...

    async def finish_run(
        self,
        run_id: str,
        status: RunStatus,
        output: str | None,
        error: ErrorBody | None,
        finished_at: datetime,
    ) -> None: ...

    async def get_run(self, run_id: str) -> RunRecord | None: ...

    async def mark_run_cancelling(self, run_id: str) -> RunStatus | None: ...

    async def insert_trace(self, trace: Trace) -> None: ...

    async def get_trace(self, trace_id: str) -> Trace | None: ...

    async def create_template_version(self, name: str, content: str, now: datetime) -> TemplateVersion: ...

    async def list_template_versions(self, name: str) -> list[TemplateVersion]: ...

    async def get_template_version(self, name: str, version: int | None) -> TemplateVersion | None: ...


@runtime_checkable
class AtomicRunStore(Protocol):
    async def finish_run_with_trace(
        self,
        trace: Trace,
        output: str | None,
        error: ErrorBody | None,
        finished_at: datetime,
    ) -> None: ...
