import pytest


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def gateway():
    from datetime import UTC, datetime, timedelta
    from itertools import count
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from agent_gateway.api.app import Dependencies, create_app
    from agent_gateway.config.models import GatewayConfig, ModelRegistration
    from agent_gateway.providers.fake import FakeProvider
    from agent_gateway.store.memory import MemoryStore

    def build(script=(), **overrides):
        clock = SimpleNamespace(seconds=0.0)
        clock.monotonic = lambda: clock.seconds
        clock.now = lambda: datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=clock.seconds)
        sleeps = []
        ids = count(1)

        async def sleep(delay):
            sleeps.append(delay)

        model = ModelRegistration(
            provider="fake", upstream_model="primary", input_usd_per_mtok=4, output_usd_per_mtok=20
        )
        registry = GatewayConfig(
            default_model="m-primary",
            models={
                "m-primary": model.model_copy(update={"fallback_model": "m-backup"}, deep=True),
                "m-backup": model.model_copy(update={"upstream_model": "backup"}, deep=True),
                "m-solo": model.model_copy(update={"upstream_model": "solo"}, deep=True),
            },
        )
        fake = FakeProvider(script)
        values = {
            "settings": SimpleNamespace(tokens=("tok-a", "tok-b")),
            "registry": registry,
            "providers": {"fake": fake},
            "store": MemoryStore(),
            "clock": clock,
            "sleep": sleep,
            "new_id": lambda prefix: f"{prefix}_{next(ids):032x}",
        }
        deps = Dependencies(**(values | overrides))
        client = TestClient(create_app(deps), headers={"Authorization": "Bearer tok-a"})
        default_body = {"model": "m-primary", "input": "hello"}
        return SimpleNamespace(
            client=client, fake=fake, deps=deps, clock=clock, sleeps=sleeps,
            run=lambda **body: client.post("/v1/runs", json=default_body | body),
        )

    return build
