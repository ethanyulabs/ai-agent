import tomllib
from pathlib import Path

from pydantic import ValidationError

from agent_gateway.config.models import GatewayConfig
from agent_gateway.tools import TOOLS


class ConfigError(ValueError):
    pass


def load_registry(path: str | Path) -> GatewayConfig:
    try:
        with Path(path).open("rb") as source:
            registry = GatewayConfig.model_validate(tomllib.load(source))
    except (OSError, ValueError, ValidationError) as error:
        raise ConfigError("invalid agent registry") from error
    for name, agent in registry.agents.items():
        if agent.model not in registry.models:
            raise ConfigError(f"{name}: primary model {agent.model} is not registered")
        if agent.fallback_model is not None and (
            agent.fallback_model not in registry.models or agent.fallback_model == agent.model
        ):
            raise ConfigError(f"{name}: invalid fallback model")
        if set(agent.tools) - TOOLS.keys():
            raise ConfigError(f"{name}: unknown tool")
    return registry
