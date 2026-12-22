import pytest

from agent_gateway.config.models import RateLimitConfig
from agent_gateway.providers.base import ModelResult


@pytest.fixture
def limited(gateway):
    g = gateway([ModelResult(text="ok")] * 4)
    g.deps.registry.models["m-primary"].rate_limit = RateLimitConfig(requests=2, window_seconds=60)
    return g


def test_r2_s1_quota_and_retry_after(limited):
    assert limited.run(model="ghost").status_code == 404
    assert limited.run(input="").status_code == 422
    assert [limited.run().status_code for _ in range(2)] == [200, 200]
    limited.clock.seconds = 0.5
    r = limited.run()
    assert r.status_code == 429
    assert r.json()["code"] == "rate_limited"
    assert r.headers["Retry-After"] == "60"
    assert len(limited.fake.calls) == len(limited.deps.store.runs) == 2


def test_different_tokens_count_separately(limited):
    assert [limited.run().status_code for _ in range(2)] == [200, 200]
    assert limited.run().status_code == 429
    limited.client.headers["Authorization"] = "Bearer tok-b"
    assert limited.run().status_code == 200


def test_r2_s3_new_window_at_boundary(limited):
    assert [limited.run().status_code for _ in range(2)] == [200, 200]
    limited.clock.seconds = 59.8
    r = limited.run()
    assert r.status_code == 429 and r.headers["Retry-After"] == "1"
    limited.clock.seconds = 60
    assert limited.run().status_code == 200


def test_different_models_count_separately(limited):
    assert limited.deps.registry.models["m-backup"].rate_limit == RateLimitConfig()
    assert limited.run(model="m-backup").status_code == 200
    assert [limited.run().status_code for _ in range(2)] == [200, 200]
    assert limited.run().status_code == 429
    response = limited.client.post("/v1/runs", json={"model": "m-backup", "input": "你好"})
    assert response.status_code == 200
    assert limited.fake.calls[-1].model == "backup"


def test_omitted_model_shares_default_model_quota(limited):
    assert limited.run().status_code == 200
    assert limited.client.post("/v1/runs", json={"input": "你好"}).status_code == 200
    r = limited.client.post("/v1/runs", json={"input": "你好"})
    assert r.status_code == 429
    assert r.json()["code"] == "rate_limited"
    assert r.headers["Retry-After"] == "60"
    assert len(limited.fake.calls) == len(limited.deps.store.runs) == 2
