import json

import pytest

from agent_gateway.providers.base import ModelResult, ProviderError, TextDelta, ToolCall


def events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = []
    for frame in response.text.strip().split("\n\n"):
        identifier, kind, data = frame.splitlines()
        event = json.loads(data.removeprefix("data: "))
        assert identifier == f"id: {event['seq_id']}"
        assert kind == f"event: {event['event']}"
        assert event["run_id"] == response.headers["X-Run-Id"]
        frames.append(event)
    assert [frame["seq_id"] for frame in frames] == list(range(1, len(frames) + 1))
    return frames


def test_r9_s1_stream_success(gateway):
    g = gateway([[TextDelta(text="你"), TextDelta(text="好"), ModelResult(text="你好")]])
    r = g.run(stream=True)
    frames = events(r)
    assert r.headers["Cache-Control"] == "no-cache"
    assert [f["event"] for f in frames] == [
        "run.start", "model.start", "model.delta", "model.delta", "model.end", "run.complete",
    ]
    assert frames[0]["data"] == {"model": "m-primary", "trace_id": r.headers["X-Trace-Id"]}
    assert "".join(f["data"]["text"] for f in frames[2:4]) == "你好"
    attempt = {"model": "m-primary", "round": 1, "attempt": 1}
    assert frames[1]["data"] == attempt
    assert frames[-2]["data"] == attempt | {
        "status": "succeeded", "input_tokens": 0, "output_tokens": 0, "error_code": None,
    }
    assert frames[-1]["data"] == {"status": "succeeded", "output": "你好", "trace_id": r.headers["X-Trace-Id"]}
    assert g.client.get(f"/v1/traces/{r.headers['X-Trace-Id']}").json()["status"] == "succeeded"


def test_stream_uses_default_model(gateway):
    g = gateway([[TextDelta(text="你好"), ModelResult(text="你好")]])
    r = g.client.post("/v1/runs", json={"input": "你好", "stream": True})
    frames = events(r)
    assert frames[0]["event"] == "run.start"
    assert frames[0]["data"]["model"] == "m-primary"
    assert frames[-1]["event"] == "run.complete"
    assert g.fake.calls[0].model == "primary"
    record = g.client.get(f"/v1/runs/{r.headers['X-Run-Id']}")
    assert record.json()["model"] == "m-primary"


def test_r9_s2_partial_output_prevents_retry(gateway):
    error = ProviderError("unavailable", retryable=True, status=503)
    g = gateway([[TextDelta(text="partial"), error]])
    r = g.run(stream=True)
    frames = events(r)
    assert [f["event"] for f in frames] == ["run.start", "model.start", "model.delta", "model.end", "run.fail"]
    assert frames[-2]["data"]["status"] == "failed"
    assert frames[-1]["data"] == {
        "code": "upstream_error", "message": "upstream request failed",
        "status": "failed", "trace_id": r.headers["X-Trace-Id"],
    }
    assert len(g.fake.calls) == 1
    assert g.client.get(f"/v1/runs/{r.headers['X-Run-Id']}").json()["status"] == "failed"


def test_r9_s3_preflight_errors_are_json(gateway):
    g = gateway()
    for body, status, code in (
        ({"model": "ghost"}, 404, "model_not_found"),
        ({"input": ""}, 422, "invalid_request"),
        ({"template": {"name": "missing"}}, 404, "template_not_found"),
    ):
        r = g.run(stream=True, **body)
        assert r.status_code == status and r.json()["code"] == code
        assert "X-Run-Id" not in r.headers
    assert not g.fake.calls and not g.deps.store.runs
    g.deps.registry.models["m-primary"].rate_limit.requests = 1
    g.fake.script = iter([[TextDelta(text="ok"), ModelResult(text="ok")]])
    assert events(g.run(stream=True))[-1]["event"] == "run.complete"
    assert g.run(stream=True).status_code == 429


def test_r9_s4_tool_events(gateway):
    request = ModelResult(text="", tool_calls=[ToolCall(id="call", name="get_weather", arguments={"city": "北京"})])
    g = gateway([request, [TextDelta(text="晴"), ModelResult(text="晴")]])
    frames = events(g.run(stream=True))
    assert [f["event"] for f in frames] == [
        "run.start", "model.start", "model.end", "tool.start", "tool.end",
        "model.start", "model.delta", "model.end", "run.complete",
    ]
    assert frames[3]["data"] == {"name": "get_weather", "arguments": {"city": "北京"}}
    assert frames[4]["data"]["result"]["condition"] == "晴"


def test_r9_s5_retry_before_first_delta(gateway):
    error = ProviderError("unavailable", retryable=True, status=503)
    g = gateway([error, [TextDelta(text="ok"), ModelResult(text="ok")]])
    frames = events(g.run(stream=True))
    assert [f["event"] for f in frames] == [
        "run.start", "model.start", "model.end", "model.start", "model.delta", "model.end", "run.complete",
    ]
    assert frames[2]["data"]["error_code"] == "upstream_error"
    assert frames[2]["data"]["status"] == "failed"
    assert frames[1]["data"]["attempt"] == 1 and frames[3]["data"]["attempt"] == 2
    assert [c.model for c in g.fake.calls] == ["primary", "primary"]


def test_stream_invalid_output_ends_in_failure(gateway):
    g = gateway([[TextDelta(text="not JSON"), ModelResult(text="not JSON")]])
    frames = events(g.run(stream=True, response_format={"type": "json_schema", "json_schema": {"type": "object"}}))
    assert frames[-1]["event"] == "run.fail"
    assert frames[-1]["data"]["code"] == "output_format_invalid"


@pytest.mark.anyio
async def test_r17_s6_provider_stream_is_closed_before_disconnect_returns(gateway):
    from anyio import Event, sleep, sleep_forever

    from agent_gateway.api.schemas import RunRequest
    from agent_gateway.core.run_service import RunService

    g = gateway()
    closed = Event()

    class Provider:
        async def stream(self, call):
            try:
                yield TextDelta(text="partial")
                await sleep_forever()
            finally:
                await sleep(0)
                closed.set()

    d = g.deps
    d.providers["fake"] = Provider()
    service = RunService(d.registry, d.providers, d.store, d.clock, d.sleep, d.new_id)
    run_id, trace_id, events = await service.stream_run(
        "caller", RunRequest(model="m-primary", input="hello", stream=True),
    )
    assert (await anext(events)).event == "run.start"
    assert (await anext(events)).event == "model.start"
    assert (await anext(events)).event == "model.delta"
    await events.aclose()
    assert closed.is_set()
    run = await d.store.get_run(run_id)
    assert run.status == "cancelled" and run.error is None
    assert (await d.store.get_trace(trace_id)).status == "cancelled"


@pytest.mark.anyio
async def test_r12_s3_failed_send_before_first_frame_records_trace(gateway):
    from starlette.requests import ClientDisconnect

    from agent_gateway.api.schemas import RunRequest
    from agent_gateway.api.sse import EventStreamResponse
    from agent_gateway.core.run_service import RunService

    g = gateway()
    d = g.deps
    service = RunService(d.registry, d.providers, d.store, d.clock, d.sleep, d.new_id)
    run_id, trace_id, events = await service.stream_run(
        "caller", RunRequest(model="m-primary", input="hello", stream=True),
    )
    response = EventStreamResponse(run_id, trace_id, events)

    async def send(message):
        assert message["type"] == "http.response.start"
        raise OSError("client disconnected")

    async def receive():
        pytest.fail("ASGI 2.4 detects disconnect through send")

    with pytest.raises(ClientDisconnect):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
    run = await d.store.get_run(run_id)
    assert run.status == "cancelled" and run.error is None
    assert (await d.store.get_trace(trace_id)).status == "cancelled"
    assert not g.fake.calls


@pytest.mark.anyio
async def test_r17_s5_cancel_stream_between_chunks(gateway):
    from contextlib import aclosing

    from agent_gateway.api.schemas import RunRequest
    from agent_gateway.core.run_service import RunService

    g = gateway([[TextDelta(text="partial"), ModelResult(text="must not be stored")]])
    d = g.deps
    service = RunService(d.registry, d.providers, d.store, d.clock, d.sleep, d.new_id)
    run_id, trace_id, stream = await service.stream_run(
        "caller", RunRequest(model="m-primary", input="hello", stream=True),
    )
    async with aclosing(stream):
        first = [await anext(stream) for _ in range(3)]
        assert [frame.event for frame in first] == ["run.start", "model.start", "model.delta"]
        assert (await service.cancel_run(run_id)).status == "cancelling"
        tail = [frame async for frame in stream]
    assert [frame.event for frame in tail] == ["run.cancelling", "model.end", "run.cancel"]
    assert [frame.seq_id for frame in first + tail] == list(range(1, 7))
    assert all(frame.run_id == run_id for frame in tail)
    assert tail[0].data == {}
    assert tail[1].data == first[1].data | {
        "status": "cancelled", "input_tokens": 0, "output_tokens": 0, "error_code": None,
    }
    assert tail[2].data == {"status": "cancelled", "trace_id": trace_id}
    assert (await d.store.get_run(run_id)).output is None


@pytest.mark.anyio
async def test_r17_s5_cancel_active_stream_http(gateway):
    import httpx
    from anyio import create_task_group, fail_after

    from agent_gateway.api.app import create_app
    from agent_gateway.providers.fake import BlockedCall

    blocked = BlockedCall(ModelResult(text="must not be stored"))
    g = gateway([[TextDelta(text="partial"), blocked]])
    transport = httpx.ASGITransport(app=create_app(g.deps))
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", headers={"Authorization": "Bearer tok-a"},
    ) as client:
        output = {}

        async def read():
            async with client.stream("POST", "/v1/runs", json={
                "model": "m-primary", "input": "hello", "stream": True,
            }) as response:
                await response.aread()
                output["events"] = events(response)

        with fail_after(3):
            async with create_task_group() as tasks:
                tasks.start_soon(read)
                await blocked.entered.wait()
                run_id = next(iter(g.deps.store.runs))
                response = await client.post(f"/v1/runs/{run_id}/cancel")
                assert response.status_code == 202 and response.json()["status"] == "cancelling"
        assert [frame["event"] for frame in output["events"]] == [
            "run.start", "model.start", "model.delta", "run.cancelling", "model.end", "run.cancel",
        ]
        assert blocked.aborted
        assert (await client.get(f"/v1/runs/{run_id}")).json()["status"] == "cancelled"


def test_r9_s2_unexpected_provider_error_still_ends_model_attempt(gateway):
    g = gateway()

    async def broken_stream(call):
        yield TextDelta(text="partial")
        raise RuntimeError("private provider diagnostic")

    g.fake.stream = broken_stream
    frames = events(g.run(stream=True))
    assert [frame["event"] for frame in frames] == [
        "run.start", "model.start", "model.delta", "model.end", "run.fail",
    ]
    assert frames[-2]["data"] == frames[1]["data"] | {
        "status": "failed", "input_tokens": 0, "output_tokens": 0, "error_code": "internal_error",
    }
    assert frames[-1]["data"]["code"] == "internal_error"
    assert frames[-1]["data"]["message"] == "internal error"
