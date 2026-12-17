import re

from agent_gateway.api.schemas import TemplateRef, TemplateVersion
from agent_gateway.core.errors import GatewayError
from agent_gateway.store.base import Store

VARIABLE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


async def render_template(store: Store, ref: TemplateRef) -> tuple[TemplateVersion, str]:
    version = await store.get_template_version(ref.name, ref.version)
    if version is None:
        raise GatewayError(404, "template_not_found", "template not found")
    missing = sorted(set(VARIABLE.findall(version.content)) - ref.variables.keys())
    if missing:
        raise GatewayError(422, "template_variable_missing", f"missing template variables: {', '.join(missing)}")
    return version, VARIABLE.sub(lambda match: ref.variables[match[1]], version.content)
