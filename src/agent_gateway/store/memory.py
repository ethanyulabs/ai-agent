from asyncio import Lock
from datetime import datetime

from agent_gateway.api.schemas import ACTIVE_RUN_STATUSES, ErrorBody, RunRecord, RunStatus, TemplateVersion, Trace


class MemoryStore:
    def __init__(self):
        self.traces: dict[str, Trace] = {}
        self.templates: dict[str, list[TemplateVersion]] = {}
        self.template_lock = Lock()
        self.runs: dict[str, RunRecord] = {}

    async def insert_run(self, run: RunRecord) -> None:
        self.runs[run.run_id] = run.model_copy(deep=True)

    async def finish_run(
        self,
        run_id: str,
        status: RunStatus,
        output: str | None,
        error: ErrorBody | None,
        finished_at: datetime,
    ) -> None:
        run = self.runs.get(run_id)
        if run is None or run.status not in ACTIVE_RUN_STATUSES:
            return
        self.runs[run_id] = run.model_copy(
            update={
                "status": status,
                "output": output,
                "error": error,
                "finished_at": finished_at.isoformat(),
            }
        )

    async def mark_run_cancelling(self, run_id: str) -> RunStatus | None:
        run = self.runs.get(run_id)
        if run is None:
            return None
        if run.status == "running":
            run = self.runs[run_id] = run.model_copy(update={"status": "cancelling"})
        return run.status

    async def get_run(self, run_id: str) -> RunRecord | None:
        run = self.runs.get(run_id)
        return run.model_copy(deep=True) if run is not None else None

    async def insert_trace(self, trace: Trace) -> None:
        self.traces[trace.trace_id] = trace.model_copy(deep=True)

    async def get_trace(self, trace_id: str) -> Trace | None:
        trace = self.traces.get(trace_id)
        return trace.model_copy(deep=True) if trace is not None else None

    async def create_template_version(self, name: str, content: str, now: datetime) -> TemplateVersion:
        async with self.template_lock:
            versions = self.templates.setdefault(name, [])
            version = TemplateVersion(name=name, version=len(versions) + 1, content=content, created_at=now.isoformat())
            versions.append(version)
        return version.model_copy()

    async def list_template_versions(self, name: str) -> list[TemplateVersion]:
        return [entry.model_copy() for entry in self.templates.get(name, [])]

    async def get_template_version(self, name: str, version: int | None) -> TemplateVersion | None:
        versions = self.templates.get(name, [])
        index = version if version is not None else len(versions)
        return versions[index - 1].model_copy() if 1 <= index <= len(versions) else None

    async def finish_run_with_trace(
        self,
        trace: Trace,
        output: str | None,
        error: ErrorBody | None,
        finished_at: datetime,
    ) -> None:
        run = self.runs.get(trace.run_id)
        if run is not None and run.status in ACTIVE_RUN_STATUSES:
            await self.finish_run(trace.run_id, trace.status, output, error, finished_at)
            await self.insert_trace(trace)
