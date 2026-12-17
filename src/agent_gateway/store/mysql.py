from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import aiomysql

from agent_gateway.api.schemas import ErrorBody, RunRecord, RunStatus, TemplateVersion, Trace
from agent_gateway.config import mysql_parameters

RUN_FIELDS = """
    run_id, trace_id, agent, status, output, error_code, error_message,
    template_name, template_version, created_at, finished_at
"""
TRACE_FIELDS = """
    trace_id, run_id, agent, model, fallback_used, attempts, rounds,
    input_tokens, output_tokens, cost_usd, latency_ms, status
"""
FINISH_RUN = """
    UPDATE `run` SET status=%s, output=%s, error_code=%s, error_message=%s, finished_at=%s
    WHERE run_id=%s AND status IN ('running', 'cancelling')
"""
INSERT_TRACE = f"""
    INSERT INTO `trace` ({TRACE_FIELDS}, created_at)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


def _sql_time(value: datetime) -> datetime:
    value = value.astimezone(UTC)
    return value.replace(tzinfo=None, microsecond=value.microsecond // 1000 * 1000)


def _utc_text(value: datetime) -> str:
    return value.replace(tzinfo=UTC).isoformat()


def _finish_args(
    run_id: str,
    status: RunStatus,
    output: str | None,
    error: ErrorBody | None,
    finished_at: datetime,
) -> tuple:
    return (
        status,
        output,
        error.code if error else None,
        error.message if error else None,
        _sql_time(finished_at),
        run_id,
    )


def _trace_args(trace: Trace, created_at: datetime) -> tuple:
    data = trace.model_dump()
    fields = [field.strip() for field in TRACE_FIELDS.split(",")]
    return (*(data[field] for field in fields), _sql_time(created_at))


class MySQLStore:
    def __init__(self, url: str):
        self.config = mysql_parameters(url)
        self.pool: aiomysql.Pool | None = None

    async def open(self) -> None:
        if self.pool is None:
            self.pool = await aiomysql.create_pool(
                **self.config,
                autocommit=True,
                charset="utf8mb4",
                connect_timeout=5,
            )

    async def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            await self.pool.wait_closed()
            self.pool = None

    def _pool(self) -> aiomysql.Pool:
        if self.pool is None:
            raise RuntimeError("MySQL store is closed")
        return self.pool

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[aiomysql.DictCursor]:
        async with self._pool().acquire() as connection:
            await connection.begin()
            try:
                async with connection.cursor(aiomysql.DictCursor) as cursor:
                    yield cursor
                await connection.commit()
            except BaseException:
                await connection.rollback()
                raise

    async def _execute(self, sql: str, args: tuple) -> None:
        async with self._pool().acquire() as connection, connection.cursor() as cursor:
            await cursor.execute(sql, args)

    async def _read(self, sql: str, args: tuple) -> list[dict[str, Any]]:
        async with self._pool().acquire() as connection, connection.cursor(aiomysql.DictCursor) as cursor:
            await cursor.execute(sql, args)
            return list(await cursor.fetchall())

    async def create_template_version(self, name: str, content: str, now: datetime) -> TemplateVersion:
        when = _sql_time(now)
        for attempt in range(3):
            try:
                async with self._transaction() as cursor:
                    await cursor.execute(
                        "SELECT COALESCE(MAX(version), 0) + 1 AS next_version "
                        "FROM prompt_template WHERE name=%s FOR UPDATE",
                        (name,),
                    )
                    row = await cursor.fetchone()
                    version = row["next_version"]
                    await cursor.execute(
                        "INSERT INTO prompt_template (name, version, content, created_at) VALUES (%s, %s, %s, %s)",
                        (name, version, content, when),
                    )
                return TemplateVersion(name=name, version=version, content=content, created_at=_utc_text(when))
            except (aiomysql.IntegrityError, aiomysql.OperationalError) as error:
                # 并发首版创建可能遇到唯一键冲突或 InnoDB 间隙锁死锁。
                if error.args[0] not in (1062, 1213) or attempt == 2:
                    raise
        raise RuntimeError("template version creation did not complete")

    async def list_template_versions(self, name: str) -> list[TemplateVersion]:
        rows = await self._read(
            "SELECT name, version, content, created_at FROM prompt_template WHERE name=%s ORDER BY version",
            (name,),
        )
        return [TemplateVersion.model_validate(row | {"created_at": _utc_text(row["created_at"])}) for row in rows]

    async def get_template_version(self, name: str, version: int | None) -> TemplateVersion | None:
        sql = "SELECT name, version, content, created_at FROM prompt_template WHERE name=%s"
        if version is None:
            rows = await self._read(sql + " ORDER BY version DESC LIMIT 1", (name,))
        else:
            rows = await self._read(sql + " AND version=%s", (name, version))
        if not rows:
            return None
        return TemplateVersion.model_validate(rows[0] | {"created_at": _utc_text(rows[0]["created_at"])})

    async def insert_run(self, run: RunRecord) -> None:
        await self._execute(
            f"INSERT INTO `run` ({RUN_FIELDS}) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                run.run_id,
                run.trace_id,
                run.agent,
                run.status,
                run.output,
                run.error.code if run.error else None,
                run.error.message if run.error else None,
                run.template_name,
                run.template_version,
                _sql_time(datetime.fromisoformat(run.created_at)),
                _sql_time(datetime.fromisoformat(run.finished_at)) if run.finished_at else None,
            ),
        )

    async def finish_run(
        self,
        run_id: str,
        status: RunStatus,
        output: str | None,
        error: ErrorBody | None,
        finished_at: datetime,
    ) -> None:
        await self._execute(FINISH_RUN, _finish_args(run_id, status, output, error, finished_at))

    async def mark_run_cancelling(self, run_id: str) -> RunStatus | None:
        async with self._transaction() as cursor:
            await cursor.execute(
                "UPDATE `run` SET status='cancelling' WHERE run_id=%s AND status='running'", (run_id,),
            )
            await cursor.execute("SELECT status FROM `run` WHERE run_id=%s", (run_id,))
            row = await cursor.fetchone()
            return row["status"] if row is not None else None

    async def get_run(self, run_id: str) -> RunRecord | None:
        rows = await self._read(f"SELECT {RUN_FIELDS} FROM `run` WHERE run_id=%s", (run_id,))
        if not rows:
            return None
        data = rows[0]
        code, message = data.pop("error_code"), data.pop("error_message")
        data["error"] = ErrorBody(code=code, message=message) if code is not None else None
        data["created_at"] = _utc_text(data["created_at"])
        if data["finished_at"] is not None:
            data["finished_at"] = _utc_text(data["finished_at"])
        return RunRecord.model_validate(data)

    async def insert_trace(self, trace: Trace) -> None:
        await self._execute(INSERT_TRACE, _trace_args(trace, datetime.now(UTC)))

    async def get_trace(self, trace_id: str) -> Trace | None:
        rows = await self._read(f"SELECT {TRACE_FIELDS} FROM `trace` WHERE trace_id=%s", (trace_id,))
        return Trace.model_validate(rows[0]) if rows else None

    async def finish_run_with_trace(
        self,
        trace: Trace,
        output: str | None,
        error: ErrorBody | None,
        finished_at: datetime,
    ) -> None:
        args = _finish_args(trace.run_id, trace.status, output, error, finished_at)
        async with self._transaction() as cursor:
            await cursor.execute(FINISH_RUN, args)
            if cursor.rowcount:
                await cursor.execute(INSERT_TRACE, _trace_args(trace, finished_at))
