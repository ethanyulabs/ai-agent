import os
from dataclasses import dataclass, field
from urllib.parse import unquote, urlsplit


@dataclass(frozen=True)
class Settings:
    tokens: tuple[str, ...] = field(repr=False)


@dataclass(frozen=True)
class RuntimeSettings:
    gateway: Settings
    database_url: str = field(repr=False)
    agents_config: str
    anthropic_key: str | None = field(repr=False)
    openai_key: str | None = field(repr=False)


def load_settings() -> RuntimeSettings:
    tokens = tuple(filter(None, os.environ.get("GATEWAY_TOKENS", "").split(",")))
    if not tokens:
        raise ValueError("GATEWAY_TOKENS is required")
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL is required")
    return RuntimeSettings(
        gateway=Settings(tokens),
        database_url=database_url,
        agents_config=os.environ.get("AGENTS_CONFIG") or "config/agents.toml",
        anthropic_key=os.environ.get("ANTHROPIC_API_KEY"),
        openai_key=os.environ.get("OPENAI_API_KEY"),
    )


def mysql_parameters(url: str, *, database_required: bool = True) -> dict:
    parsed = urlsplit(url)
    database = unquote(parsed.path.removeprefix("/"))
    if parsed.scheme != "mysql" or not parsed.hostname or not parsed.username or (database_required and not database):
        raise ValueError("invalid MySQL DATABASE_URL")
    if "/" in database or parsed.query or parsed.fragment:
        raise ValueError("invalid MySQL DATABASE_URL")
    return {
        "host": parsed.hostname,
        "port": parsed.port or 3306,
        "user": unquote(parsed.username),
        "password": unquote(parsed.password or ""),
        "db": database or None,
    }
