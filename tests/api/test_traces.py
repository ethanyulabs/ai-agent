import pytest

from agent_gateway.providers.base import ModelResult, Usage


@pytest.mark.parametrize(("input_tokens", "output_tokens", "cost"), [(1000, 500, "0.014000"), (0, 0, "0.000000")])
def test_r12_s1_success_trace(gateway, input_tokens, output_tokens, cost):
    usage = Usage(input_tokens=input_tokens, output_tokens=output_tokens)
    g = gateway([ModelResult(text="ok", usage=usage)])
    times = iter([0.0, 0.0, 1.2])
    g.clock.monotonic = lambda: next(times)
    body = g.run().json()
    response = g.client.get(f"/v1/traces/{body['trace_id']}")
    assert response.status_code == 200
    assert response.json() == {
        "trace_id": body["trace_id"], "run_id": body["run_id"], "agent": "assistant", "model": "m-primary",
        "fallback_used": False, "attempts": 1, "rounds": 1, "input_tokens": input_tokens,
        "output_tokens": output_tokens, "cost_usd": cost, "latency_ms": 1200, "status": "succeeded",
    }


def test_r12_s4_unknown_trace(gateway):
    r = gateway().client.get("/v1/traces/trace_missing")
    assert r.status_code == 404
    assert r.json().get("code") == "trace_not_found"
