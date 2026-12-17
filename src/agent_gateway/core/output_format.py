import json

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from jsonschema.validators import SPECIFICATIONS
from referencing.exceptions import Unresolvable

from agent_gateway.core.errors import GatewayError


def reject_constant(value: str):
    raise ValueError("invalid JSON constant")


def validate_output(text: str, schema: dict | None) -> None:
    if schema is None:
        return
    # 不访问调用方 schema 引用的外部资源。
    validator = Draft202012Validator(schema, registry=SPECIFICATIONS)
    try:
        validator.validate(json.loads(text, parse_constant=reject_constant))
    except (ValueError, ValidationError, Unresolvable, RecursionError):
        raise GatewayError(502, "output_format_invalid", "model output does not match the JSON schema") from None
