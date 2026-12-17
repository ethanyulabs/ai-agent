from collections.abc import AsyncIterator
from typing import Any, Literal, Protocol

from pydantic import BaseModel, PrivateAttr


class ToolSpec(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any]


class Message(BaseModel):
    role: Literal["user", "assistant", "tool"]
    text: str = ""
    tool_calls: list[ToolCall] = []  # role 为 assistant 时
    tool_call_id: str | None = None  # role 为 tool 时
    tool_result: dict[str, Any] | None = None  # role 为 tool 时
    _anthropic_content: list[dict[str, Any]] | None = PrivateAttr(default=None)


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class ModelCall(BaseModel):
    model: str  # 上游模型 id（注册里的 upstream_model）
    system: str | None
    messages: list[Message]
    tools: list[ToolSpec] = []
    json_schema: dict[str, Any] | None = None  # 结构化输出的 schema
    max_output_tokens: int
    timeout_seconds: float


class ModelResult(BaseModel):
    text: str
    tool_calls: list[ToolCall] = []
    usage: Usage = Usage()
    _anthropic_content: list[dict[str, Any]] | None = PrivateAttr(default=None)


class TextDelta(BaseModel):
    text: str


class ProviderError(Exception):
    def __init__(self, message: str, *, retryable: bool, status: int | None = None, code: str = "upstream_error"):
        super().__init__(message)
        self.retryable = retryable
        self.status = status
        self.code = code


class Provider(Protocol):
    async def complete(self, call: ModelCall) -> ModelResult: ...
    def stream(self, call: ModelCall) -> AsyncIterator[TextDelta | ModelResult]: ...  # 末尾恰好一个 ModelResult
