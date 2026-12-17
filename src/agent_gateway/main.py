import logging
from asyncio import sleep
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime
from time import monotonic
from uuid import uuid4

from agent_gateway.api.app import Dependencies, create_app
from agent_gateway.config import load_settings
from agent_gateway.core.registry import load_registry
from agent_gateway.providers.anthropic import AnthropicProvider
from agent_gateway.providers.openai import OpenAIProvider
from agent_gateway.store.memory import MemoryStore
from agent_gateway.store.mysql import MySQLStore


class SystemClock:
    monotonic = staticmethod(monotonic)

    @staticmethod
    def now() -> datetime:
        return datetime.now(UTC)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("agent_gateway").setLevel(logging.INFO)
    # SDK 和传输层的调试日志可能包含未经脱敏的响应头。
    for namespace in ("anthropic", "openai", "httpx", "httpx2", "httpcore", "httpcore2", "hpack", "h2"):
        logging.getLogger(namespace).setLevel(logging.WARNING)


def production_app():
    configure_logging()
    settings = load_settings()
    registry = load_registry(settings.agents_config)
    store = MemoryStore() if settings.database_url == "memory://" else MySQLStore(settings.database_url)
    providers: dict = {}
    deps = Dependencies(settings.gateway, registry, providers, store, SystemClock(), sleep, new_id)

    @asynccontextmanager
    async def lifespan(app):
        async with AsyncExitStack() as cleanup:
            if isinstance(store, MySQLStore):
                await store.open()
                cleanup.push_async_callback(store.close)
            anthropic = AnthropicProvider(settings.anthropic_key, timeout=registry.retry.timeout_seconds)
            cleanup.push_async_callback(anthropic.close)
            openai = OpenAIProvider(settings.openai_key, timeout=registry.retry.timeout_seconds)
            cleanup.push_async_callback(openai.close)
            providers.update(anthropic=anthropic, openai=openai)
            yield

    return create_app(deps, lifespan=lifespan)


app = production_app()
