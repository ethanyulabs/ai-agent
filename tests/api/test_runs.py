import pytest

from agent_gateway.providers.base import ModelResult


def test_r3_s1_non_stream_success(gateway):
    g = gateway([ModelResult(text="你好")])
    r = g.run()
    assert r.status_code == 200
    body = r.json()
    assert body == {
        "run_id": r.headers["X-Run-Id"], "trace_id": r.headers["X-Trace-Id"], "status": "succeeded", "output": "你好",
    }
    assert body["run_id"].startswith("run_")
    assert body["trace_id"].startswith("trace_")
    assert g.fake.calls[0].model == "primary"
    assert g.fake.calls[0].messages[0].text == "hello"


def test_r3_s2_unknown_agent(gateway):
    g = gateway()
    r = g.run(agent="missing")
    assert r.status_code == 404
    assert r.json()["code"] == "agent_not_found"
    assert not g.fake.calls


@pytest.mark.parametrize("body", [{"agent": "assistant"}, {"agent": "assistant", "input": ""}])
def test_r3_s3_invalid_request(gateway, body):
    r = gateway().client.post("/v1/runs", json=body)
    assert r.status_code == 422
    assert r.json()["code"] == "invalid_request"
    assert "input" in r.json()["message"]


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
    assert run["output"] == "ok" and run["error"] is None
    assert run["created_at"] and run["finished_at"]


def test_r4_s3_unknown_run(gateway):
    r = gateway().client.get("/v1/runs/run_missing")
    assert r.status_code == 404
    assert r.json().get("code") == "run_not_found"
