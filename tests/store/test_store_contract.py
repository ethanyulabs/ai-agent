from datetime import UTC, datetime
from decimal import Decimal

import pytest

from agent_gateway.api.schemas import ErrorBody, RunRecord, Trace
from agent_gateway.store.memory import MemoryStore
from agent_gateway.store.mysql import MySQLStore

CASES = ["memory", pytest.param("mysql", marks=pytest.mark.mysql)]
NOW = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture(params=CASES)
async def store(request, mysql_url):
    if request.param == "memory":
        yield MemoryStore()
    else:
        store = MySQLStore(await mysql_url())
        await store.open()
        try:
            yield store
        finally:
            await store.close()


@pytest.mark.anyio
async def test_template_store_contract(store):
    assert await store.list_template_versions("greeting") == []
    assert await store.get_template_version("greeting", None) is None
    first = await store.create_template_version("greeting", "one", NOW)
    second = await store.create_template_version("greeting", "two", NOW)
    assert [first.version, second.version] == [1, 2]
    assert await store.list_template_versions("greeting") == [first, second]
    assert await store.get_template_version("greeting", None) == second
    assert await store.get_template_version("greeting", 1) == first
    assert await store.get_template_version("greeting", 3) is None


@pytest.mark.anyio
async def test_run_and_trace_store_contract(store):
    run = RunRecord(
        run_id="run_a",
        trace_id="trace_a",
        agent="assistant",
        status="running",
        output=None,
        error=None,
        template_name=None,
        template_version=None,
        created_at=NOW.isoformat(),
        finished_at=None,
    )
    assert await store.get_run("run_a") is None
    await store.insert_run(run)
    assert await store.get_run("run_a") == run
    error = ErrorBody(code="upstream_error", message="upstream request failed")
    await store.finish_run("run_a", "failed", None, error, NOW)
    failed = await store.get_run("run_a")
    assert failed.status == "failed" and failed.error == error
    assert datetime.fromisoformat(failed.finished_at) == NOW
    assert await store.get_trace("trace_a") is None
    trace = Trace(
        trace_id="trace_a",
        run_id="run_a",
        agent="assistant",
        status="failed",
        model="m-primary",
        fallback_used=False,
        attempts=1,
        rounds=0,
        input_tokens=0,
        output_tokens=0,
        cost_usd=Decimal("0.000000"),
        latency_ms=20,
    )
    await store.insert_trace(trace)
    assert await store.get_trace("trace_a") == trace


@pytest.mark.anyio
async def test_concurrent_template_versions(store):
    from asyncio import gather

    versions = await gather(
        store.create_template_version("same", "one", NOW),
        store.create_template_version("same", "two", NOW),
        store.create_template_version("same", "three", NOW),
    )
    assert sorted(version.version for version in versions) == [1, 2, 3]
    assert {version.content for version in await store.list_template_versions("same")} == {"one", "two", "three"}


def test_r16_s1_store_protocol_remains_usable(gateway):
    from types import SimpleNamespace

    from agent_gateway.providers.base import ModelResult

    storage = MemoryStore()
    names = (
        "create_template_version", "list_template_versions", "get_template_version", "insert_run", "finish_run",
        "get_run", "insert_trace", "get_trace", "mark_run_cancelling",
    )
    legacy = SimpleNamespace(**{name: getattr(storage, name) for name in names})
    g = gateway([ModelResult(text="stored")], store=legacy)
    result = g.run()
    assert result.status_code == 200
    run_id, trace_id = result.headers["X-Run-Id"], result.headers["X-Trace-Id"]
    assert g.client.get(f"/v1/runs/{run_id}").json()["output"] == "stored"
    assert g.client.get(f"/v1/traces/{trace_id}").json()["status"] == "succeeded"


@pytest.mark.anyio
async def test_cancelling_is_atomic_and_terminal_records_stay_immutable(store):
    from asyncio import gather

    run = RunRecord(
        run_id="run_cancel", trace_id="trace_cancel", agent="assistant", status="running", output=None, error=None,
        template_name=None, template_version=None, created_at=NOW.isoformat(), finished_at=None,
    )
    assert await store.mark_run_cancelling("missing") is None
    await store.insert_run(run)
    assert await gather(store.mark_run_cancelling(run.run_id), store.mark_run_cancelling(run.run_id)) == [
        "cancelling", "cancelling",
    ]
    await store.finish_run(run.run_id, "cancelled", None, None, NOW)
    snapshot = await store.get_run(run.run_id)
    assert snapshot.status == "cancelled" and snapshot.finished_at is not None
    assert await store.mark_run_cancelling(run.run_id) == "cancelled"
    await store.finish_run(run.run_id, "succeeded", "late result", None, NOW)
    assert await store.get_run(run.run_id) == snapshot
