from typing import Any

from agent_gateway.providers.base import ToolSpec


def _spec(name: str, description: str, argument: str) -> ToolSpec:
    return ToolSpec(name=name, description=description, parameters={
        "type": "object", "properties": {argument: {"type": "string"}},
        "required": [argument], "additionalProperties": False,
    })


TOOLS = {
    "get_weather": _spec("get_weather", "返回城市的模拟天气", "city"),
    "search_docs": _spec("search_docs", "返回模拟文档搜索结果", "query"),
}


def specs(names: list[str]) -> list[ToolSpec]:
    return [TOOLS[name] for name in names]


def call(name: str, arguments: dict[str, Any], enabled: list[str]) -> dict[str, Any]:
    if name not in enabled or name not in TOOLS:
        return {"error": "unknown_tool", "name": name}
    if name == "get_weather":
        return {"city": arguments.get("city"), "condition": "晴", "temperature_c": 25}
    return {
        "query": arguments.get("query"),
        "results": [{"title": f"示例文档 {letter}", "snippet": "这是 mock 数据"} for letter in ("A", "B")],
    }
