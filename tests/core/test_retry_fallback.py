import pytest

from agent_gateway.providers.base import ModelResult, ProviderError


def unavailable():
    return ProviderError("private upstream reply", retryable=True, status=503)


def get_trace(g, response):
    return g.client.get(f"/v1/traces/{response.headers['X-Trace-Id']}").json()


def test_r5_s1_retry_on_same_model(gateway):
    g = gateway([unavailable(), ModelResult(text="ok")])
    r = g.run()
    assert r.status_code == 200 and r.json()["output"] == "ok"
    trace = get_trace(g, r)
    assert (trace["attempts"], trace["model"], trace["fallback_used"]) == (2, "m-primary", False)
    assert g.sleeps == [0.5]


def test_r5_s2_nonretryable_does_not_fallback(gateway):
    g = gateway([ProviderError("private upstream reply", retryable=False, status=400)])
    r = g.run()
    assert r.status_code == 502 and r.json()["code"] == "upstream_error"
    assert "private" not in r.text and len(g.fake.calls) == 1 and not g.sleeps


@pytest.mark.parametrize(("model", "fallback_model", "upstream", "backup"), [
    ("m-primary", "m-backup", "primary", "backup"),
    ("m-backup", "m-primary", "backup", "primary"),
])
def test_r6_s1_fallback_success(gateway, model, fallback_model, upstream, backup):
    g = gateway([unavailable()] * 3 + [ModelResult(text="backup")])
    registration = g.deps.registry.models[model]
    g.deps.registry.models[model] = registration.model_copy(update={"fallback_model": fallback_model})
    r = g.run(model=model)
    assert r.status_code == 200 and r.json()["output"] == "backup"
    trace = get_trace(g, r)
    assert (trace["attempts"], trace["model"], trace["fallback_used"]) == (4, fallback_model, True)
    assert g.sleeps == [0.5, 1.0]
    assert [c.model for c in g.fake.calls] == [upstream] * 3 + [backup]
    record = g.client.get(f"/v1/runs/{r.headers['X-Run-Id']}").json()
    assert record["model"] == model


def test_omitted_model_uses_default_fallback(gateway):
    g = gateway([unavailable()] * 3 + [ModelResult(text="backup")])
    r = g.client.post("/v1/runs", json={"input": "你好"})
    assert r.status_code == 200 and r.json()["output"] == "backup"
    assert [call.model for call in g.fake.calls] == ["primary"] * 3 + ["backup"]
    trace = get_trace(g, r)
    assert (trace["attempts"], trace["model"], trace["fallback_used"]) == (4, "m-backup", True)
    record = g.client.get(f"/v1/runs/{r.headers['X-Run-Id']}")
    assert record.json()["model"] == "m-primary"


def test_r6_s2_fallback_exhausted(gateway):
    g = gateway([unavailable()] * 6)
    registration = g.deps.registry.models["m-backup"]
    g.deps.registry.models["m-backup"] = registration.model_copy(update={"fallback_model": "m-solo"})
    r = g.run()
    assert r.status_code == 502 and r.json()["code"] == "upstream_unavailable"
    assert r.headers["X-Run-Id"].startswith("run_")
    assert [call.model for call in g.fake.calls] == ["primary"] * 3 + ["backup"] * 3
    assert g.sleeps == [0.5, 1.0, 0.5, 1.0]


def test_r6_s3_no_fallback(gateway):
    g = gateway([unavailable()] * 3)
    r = g.client.post("/v1/runs", json={"model": "m-solo", "input": "hello"})
    assert r.status_code == 502 and r.json()["code"] == "upstream_unavailable"
    assert len(g.fake.calls) == 3


def test_r4_s2_read_failed_run(gateway):
    g = gateway([unavailable()] * 6)
    r = g.run()
    record = g.client.get(f"/v1/runs/{r.headers['X-Run-Id']}")
    assert record.status_code == 200
    assert record.json()["status"] == "failed" and record.json()["output"] is None
    assert record.json()["error"]["code"] == "upstream_unavailable"


def test_r12_s3_read_failed_trace(gateway):
    g = gateway([unavailable()] * 6)
    trace = get_trace(g, g.run())
    assert trace["status"] == "failed" and trace["attempts"] == 6
    assert trace["input_tokens"] == 0 and trace["rounds"] == 0 and trace["cost_usd"] == "0.000000"


@pytest.mark.anyio
async def test_r5_s1_attempt_deadline_retries_a_stalled_provider(gateway):
    from anyio import fail_after, sleep_forever

    from agent_gateway.api.schemas import RunRequest
    from agent_gateway.core.run_service import RunService

    class Provider:
        count = 0

        async def complete(self, call):
            self.count += 1
            if self.count == 1:
                await sleep_forever()
            return ModelResult(text="ok")

    g = gateway()
    g.deps.registry.retry.timeout_seconds = 0.01
    provider = Provider()
    g.deps.providers["fake"] = provider
    d = g.deps
    service = RunService(d.registry, d.providers, d.store, d.clock, d.sleep, d.new_id)
    with fail_after(0.5):
        result = await service.create_run("caller", RunRequest(model="m-primary", input="hi"))
    assert result.output == "ok" and provider.count == 2
