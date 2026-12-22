import tomllib
from pathlib import Path

from pydantic import ValidationError

from agent_gateway.config.models import GatewayConfig


class ConfigError(ValueError):
    pass


def load_registry(path: str | Path) -> GatewayConfig:
    try:
        with Path(path).open("rb") as source:
            registry = GatewayConfig.model_validate(tomllib.load(source))
    except ValidationError as error:
        fields = ", ".join(".".join(map(str, detail["loc"])) for detail in error.errors(include_input=False))
        raise ConfigError(f"invalid model registry fields: {fields}") from None
    except (OSError, ValueError) as error:
        raise ConfigError("invalid model registry") from error
    if registry.default_model not in registry.models:
        raise ConfigError(f"default_model must name a registered model: {registry.default_model!r}")
    for name, registration in registry.models.items():
        fallback = registration.fallback_model
        if fallback is None:
            continue
        if fallback == name:
            raise ConfigError(f"{name}: fallback_model must point to a different model")
        if fallback not in registry.models:
            raise ConfigError(f"{name}: fallback_model must point to a registered model")
    return registry
