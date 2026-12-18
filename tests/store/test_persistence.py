import httpx
import pytest

from agent_gateway.api.app import create_app
from agent_gateway.providers.base import ModelResult
from agent_gateway.store.mysql import MySQLStore


@pytest.mark.mysql
@pytest.mark.anyio
async def test_r16_s1_survives_a_new_application(mysql_url, gateway):
    dsn = await mysql_url()
    first = MySQLStore(dsn)
    await first.open()
    g = gateway([ModelResult(text="你好")], store=first)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(g.deps)),
            base_url="http://test",
            headers={"Authorization": "Bearer tok-a"},
        ) as client:
            created = await client.post("/v1/templates/greeting", json={"content": "Hello {{name}}"})
            assert created.status_code == 201
            run = await client.post(
                "/v1/runs",
                json={
                    "model": "m-primary",
                    "input": "hello",
                    "template": {"name": "greeting", "variables": {"name": "Ada"}},
                },
            )
            assert run.status_code == 200
            paths = (
                "/v1/templates/greeting",
                f"/v1/runs/{run.json()['run_id']}",
                f"/v1/traces/{run.json()['trace_id']}",
            )
            previous = [(await client.get(path)).json() for path in paths]
    finally:
        await first.close()

    second = MySQLStore(dsn)
    await second.open()
    g.deps.store = second
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(g.deps)),
            base_url="http://test",
            headers={"Authorization": "Bearer tok-a"},
        ) as client:
            for path, value in zip(paths, previous, strict=True):
                response = await client.get(path)
                assert response.status_code == 200
                assert response.json() == value
    finally:
        await second.close()


@pytest.mark.mysql
@pytest.mark.anyio
async def test_r16_s2_cancelled_run_and_trace_survive_restart(mysql_url, gateway):
    from anyio import create_task_group, fail_after

    from agent_gateway.providers.fake import BlockedCall

    dsn = await mysql_url()
    blocked = BlockedCall(ModelResult(text="must not be saved"))
    run_id = "run_mysql_cancel"
    trace_id = "trace_mysql_cancel"

    def client_for(deps):
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(deps)),
            base_url="http://test", headers={"Authorization": "Bearer tok-a"},
        )

    first = MySQLStore(dsn)
    await first.open()
    d = gateway([blocked], store=first, new_id=lambda prefix: f"{prefix}_mysql_cancel").deps
    try:
        async with client_for(d) as client:
            execution = {}

            async def run():
                execution["response"] = await client.post("/v1/runs", json={"model": "m-primary", "input": "hello"})

            with fail_after(5):
                async with create_task_group() as group:
                    group.start_soon(run)
                    await blocked.entered.wait()
                    response = await client.post(f"/v1/runs/{run_id}/cancel")
                    assert response.status_code == 202 and response.json()["status"] == "cancelling"
            assert execution["response"].status_code == 409 and blocked.aborted
    finally:
        await first.close()

    second = d.store = MySQLStore(dsn)
    await second.open()
    try:
        async with client_for(d) as client:
            response = await client.get(f"/v1/runs/{run_id}")
            assert response.status_code == 200
            run = response.json()
            assert run["status"] == "cancelled" and run["finished_at"] is not None
            assert run["error"] is None and run["output"] is None
            trace = await client.get(f"/v1/traces/{trace_id}")
            assert trace.status_code == 200 and trace.json()["status"] == "cancelled"
            repeated = await client.post(f"/v1/runs/{run_id}/cancel")
            assert repeated.status_code == 202 and repeated.json() == run
    finally:
        await second.close()
