import pytest

from agent_gateway.providers.base import ModelResult, ProviderError


def test_r3_s1_non_stream_success(gateway):
    g = gateway([ModelResult(text="你好")])
    r = g.run(input="你好")
    assert r.status_code == 200
    body = r.json()
    assert body == {
        "run_id": r.headers["X-Run-Id"], "trace_id": r.headers["X-Trace-Id"], "status": "succeeded", "output": "你好",
    }
    assert body["run_id"].startswith("run_")
    assert body["trace_id"].startswith("trace_")
    assert g.fake.calls[0].model == "primary"
    assert g.fake.calls[0].messages[0].text == "你好"


def test_unknown_model(gateway):
    g = gateway()
    r = g.client.post("/v1/runs", json={"model": "ghost", "input": "你好"})
    assert r.status_code == 404
    assert r.json() == {"code": "model_not_found", "message": "model not found"}
    assert not g.fake.calls and not g.deps.store.runs


@pytest.mark.parametrize(
    "fields", [{"agent": "assistant"}, {}, {"model": None}], ids=["legacy-field", "omitted", "null"],
)
def test_default_model_request(gateway, fields):
    g = gateway([ModelResult(text="你好")])
    r = g.client.post("/v1/runs", json={"input": "你好"} | fields)
    assert r.status_code == 200
    assert g.fake.calls[0].model == "primary"
    record = g.client.get(f"/v1/runs/{r.headers['X-Run-Id']}")
    assert record.json()["model"] == "m-primary"


def test_empty_model_is_invalid(gateway):
    g = gateway([ModelResult(text="ok")])
    g.deps.registry.models["m-primary"].rate_limit.requests = 1
    r = g.run(model="")
    assert r.status_code == 422
    assert r.json() == {"code": "invalid_request", "message": "invalid fields: model"}
    assert not g.fake.calls and not g.deps.store.runs
    assert g.run().status_code == 200


@pytest.mark.parametrize("requested_fallback", ["m-backup", "ghost", "m-solo"])
def test_r1_s9_request_fallback_is_ignored(gateway, requested_fallback):
    unavailable = ProviderError("unavailable", retryable=True, status=503)
    g = gateway([unavailable] * 6)
    r = g.run(model="m-solo", fallback_model=requested_fallback, input="你好")
    assert r.status_code == 502 and r.json()["code"] == "upstream_unavailable"
    assert [call.model for call in g.fake.calls] == ["solo"] * 3


@pytest.mark.parametrize("body", [{"model": "m-primary"}, {"model": "m-primary", "input": ""}])
def test_r3_s3_invalid_request(gateway, body):
    r = gateway().client.post("/v1/runs", json=body)
    assert r.status_code == 422
    assert r.json() == {"code": "invalid_request", "message": "invalid fields: input"}


def test_r3_s4_inline_prompt(gateway):
    g = gateway([ModelResult(text="ok")])
    assert g.run(prompt="be brief").status_code == 200
    assert g.fake.calls[0].system == "be brief"


def test_r4_s1_read_successful_run(gateway):
    g = gateway([ModelResult(text="ok")])
    body = g.run().json()
    run = g.client.get(f"/v1/runs/{body.get('run_id')}").json()
    assert run.get("status") == "succeeded"
    assert run["trace_id"] == body["trace_id"]
    assert run["model"] == "m-primary" and "agent" not in run
    assert run["output"] == "ok" and run["error"] is None
    assert run["created_at"] and run["finished_at"]


def test_r4_s3_unknown_run(gateway):
    r = gateway().client.get("/v1/runs/run_missing")
    assert r.status_code == 404
    assert r.json().get("code") == "run_not_found"
