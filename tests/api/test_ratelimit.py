import pytest

from agent_gateway.config.models import AgentConfig, RateLimitConfig
from agent_gateway.providers.base import ModelResult


@pytest.fixture
def limited(gateway):
    g = gateway([ModelResult(text="ok")] * 4)
    g.deps.registry.agents["assistant"].rate_limit = RateLimitConfig(requests=2, window_seconds=60)
    g.deps.registry.agents["other"] = AgentConfig(model="m-primary")
    return g


def test_r2_s1_quota_and_retry_after(limited):
    assert limited.run(agent="missing").status_code == 404
    assert limited.run(input="").status_code == 422
    assert [limited.run().status_code for _ in range(2)] == [200, 200]
    limited.clock.seconds = 0.5
    r = limited.run()
    assert r.status_code == 429
    assert r.json()["code"] == "rate_limited"
    assert r.headers["Retry-After"] == "60"
    assert len(limited.fake.calls) == len(limited.deps.store.runs) == 2


def test_r2_s2_tokens_and_agents_count_separately(limited):
    assert [limited.run().status_code for _ in range(2)] == [200, 200]
    assert limited.run().status_code == 429
    assert limited.run(agent="other").status_code == 200
    limited.client.headers["Authorization"] = "Bearer tok-b"
    assert limited.run().status_code == 200


def test_r2_s3_new_window_at_boundary(limited):
    assert [limited.run().status_code for _ in range(2)] == [200, 200]
    limited.clock.seconds = 59.8
    r = limited.run()
    assert r.status_code == 429 and r.headers["Retry-After"] == "1"
    limited.clock.seconds = 60
    assert limited.run().status_code == 200
