from contextlib import aclosing

import httpx
import pytest
from anyio import create_task_group, fail_after

from agent_gateway.api.app import create_app
from agent_gateway.api.schemas import RunRecord, RunRequest
from agent_gateway.core.run_service import RunService
from agent_gateway.providers.base import ModelResult, ToolCall, Usage
from agent_gateway.providers.fake import BlockedCall


def tool_response():
    return ModelResult(
        text="", tool_calls=[ToolCall(id="weather", name="get_weather", arguments={"city": "北京"})],
        usage=Usage(input_tokens=7, output_tokens=3),
    )


def source_run(run_id="run_stale", status="running"):
    return RunRecord(
        run_id=run_id, trace_id="trace_stale", agent="assistant", status=status, output=None, error=None,
        template_name=None, template_version=None, created_at="2026-01-01T00:00:00+00:00", finished_at=None,
    )


@pytest.mark.anyio
@pytest.mark.parametrize("completed_round", [False, True])
async def test_r17_s1_cancels_active_provider_and_preserves_completed_usage(gateway, completed_round):
    blocked = BlockedCall(ModelResult(text="must not be saved"))
    g = gateway([tool_response(), blocked] if completed_round else [blocked])
    g.deps.registry.agents["assistant"].tools = ["get_weather"]
    transport = httpx.ASGITransport(app=create_app(g.deps))
    headers = {"Authorization": "Bearer tok-a"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test", headers=headers) as client:
        result = {}

        async def run():
            result["response"] = await client.post("/v1/runs", json={"agent": "assistant", "input": "hello"})

        with fail_after(3):
            async with create_task_group() as tasks:
                tasks.start_soon(run)
                await blocked.entered.wait()
                run_id = next(iter(g.deps.store.runs))
                cancelled = await client.post(f"/v1/runs/{run_id}/cancel")
                assert cancelled.status_code == 202 and cancelled.json()["status"] == "cancelling"

        response = result["response"]
        assert response.status_code == 409 and response.json()["code"] == "run_cancelled"
        assert response.headers["X-Run-Id"] == run_id
        assert response.json()["message"] == "run was cancelled"
        saved = (await client.get(f"/v1/runs/{run_id}")).json()
        assert saved["status"] == "cancelled" and saved["output"] is None and saved["error"] is None
        trace = (await client.get(f"/v1/traces/{response.headers['X-Trace-Id']}")).json()
        assert trace["status"] == "cancelled" and trace["attempts"] == len(g.fake.calls) == int(completed_round) + 1
        assert trace["rounds"] == int(completed_round) and trace["input_tokens"] == 7 * int(completed_round)
        assert trace["output_tokens"] == 3 * int(completed_round)
        assert blocked.aborted


def test_r17_s2_cannot_cancel_finished_run(gateway):
    g = gateway([ModelResult(text="saved")])
    run_id = g.run().json()["run_id"]
    response = g.client.post(f"/v1/runs/{run_id}/cancel")
    assert response.status_code == 409 and response.json()["code"] == "run_not_cancellable"
    run = g.client.get(f"/v1/runs/{run_id}").json()
    assert run["status"] == "succeeded" and run["output"] == "saved"


def test_r17_s3_unknown_run_and_unauthenticated_request(gateway):
    g = gateway()
    path = "/v1/runs/run_missing/cancel"
    response = g.client.post(path)
    assert response.status_code == 404 and response.json()["code"] == "run_not_found"
    assert g.client.post(path, headers={"Authorization": "Bearer unknown"}).status_code == 401


@pytest.mark.anyio
async def test_r17_s4_repeated_cancel_returns_cancelled(gateway):
    g = gateway()
    run = source_run(status="cancelled")
    await g.deps.store.insert_run(run)
    transport = httpx.ASGITransport(app=create_app(g.deps))
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", headers={"Authorization": "Bearer tok-a"},
    ) as client:
        for _ in range(2):
            response = await client.post(f"/v1/runs/{run.run_id}/cancel")
            assert response.status_code == 202 and response.json() == run.model_dump()


@pytest.mark.anyio
async def test_r17_s7_stale_running_run_can_be_cancelled_without_trace(gateway):
    g = gateway()
    run = source_run()
    await g.deps.store.insert_run(run)
    transport = httpx.ASGITransport(app=create_app(g.deps))
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", headers={"Authorization": "Bearer tok-a"},
    ) as client:
        response = await client.post(f"/v1/runs/{run.run_id}/cancel")
        assert response.status_code == 202 and response.json()["status"] == "cancelled"
        assert (await client.get(f"/v1/runs/{run.run_id}")).json()["status"] == "cancelled"
        assert (await client.get(f"/v1/traces/{run.trace_id}")).status_code == 404


@pytest.mark.anyio
async def test_r17_s8_cancel_before_next_round(gateway):
    g = gateway([tool_response(), ModelResult(text="must not run")])
    d = g.deps
    d.registry.agents["assistant"].tools = ["get_weather"]
    service = RunService(d.registry, d.providers, d.store, d.clock, d.sleep, d.new_id)
    run_id, trace_id, stream = await service.stream_run(
        "caller", RunRequest(agent="assistant", input="hello", stream=True),
    )
    async with aclosing(stream):
        while (await anext(stream)).event != "tool.end":
            pass
        assert (await service.cancel_run(run_id)).status == "cancelling"
        async for _ in stream:
            pass
    assert len(g.fake.calls) == 1
    trace = await d.store.get_trace(trace_id)
    assert trace.rounds == 1 and trace.status == "cancelled"
