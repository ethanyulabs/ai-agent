from decimal import Decimal
from typing import Annotated, Any, Literal

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import BaseModel, Field, model_validator
from pydantic_core import PydanticCustomError

TemplateName = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,127}$")]

RunStatus = Literal["running", "cancelling", "succeeded", "failed", "cancelled"]
ACTIVE_RUN_STATUSES = frozenset({"running", "cancelling"})

class ResponseFormat(BaseModel):
    type: Literal["text", "json_schema"] = "text"
    json_schema: dict[str, Any] | None = None      # type 为 json_schema 时必填，顶层 type 必须是 object

    @model_validator(mode="after")
    def check_schema(self):
        if self.type == "json_schema":
            if self.json_schema is None or self.json_schema.get("type") != "object":
                raise PydanticCustomError("json_schema_object_required", "json_schema top-level type must be object")
            try:
                Draft202012Validator.check_schema(self.json_schema)
            except SchemaError:
                raise ValueError("invalid JSON schema") from None
        return self


class TemplateRef(BaseModel):
    name: TemplateName
    version: int | None = Field(default=None, ge=1)  # 缺省取最大的版本
    variables: dict[str, str] = {}

class RunRequest(BaseModel):
    model: str | None = Field(default=None, min_length=1)
    input: str = Field(min_length=1)                 # 用户消息
    prompt: str | None = None                        # 系统提示；与 template 互斥
    template: TemplateRef | None = None
    response_format: ResponseFormat | None = None    # 缺省等同 {"type": "text"}
    stream: bool = False

    @model_validator(mode="after")
    def check_prompt(self):
        if self.prompt is not None and self.template is not None:
            raise ValueError("prompt and template are mutually exclusive")
        return self

    @property
    def output_schema(self) -> dict[str, Any] | None:
        if self.response_format is not None and self.response_format.type == "json_schema":
            return self.response_format.json_schema
        return None


class ErrorBody(BaseModel):
    code: str
    message: str

class RunResponse(BaseModel):                        # POST /v1/runs 非流式成功
    run_id: str                                      # "run_" + 32 位十六进制
    status: RunStatus                                # 成功响应里恒为 "succeeded"
    output: str
    trace_id: str                                    # "trace_" + 32 位十六进制

class RunRecord(BaseModel):                          # GET /v1/runs/{run_id}
    run_id: str
    trace_id: str
    model: str
    status: RunStatus
    output: str | None                               # 未成功时为 null
    error: ErrorBody | None                          # 未失败时为 null
    template_name: str | None
    template_version: int | None
    created_at: str                                  # ISO 8601，UTC
    finished_at: str | None

class Trace(BaseModel):                              # GET /v1/traces/{trace_id}
    trace_id: str
    run_id: str
    model: str                                       # 最近一次实际调用的注册模型名
    fallback_used: bool
    attempts: int                                    # 上游调用总次数，含失败的
    rounds: int                                      # 得到模型回答的轮数
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal                                # JSON 里是 6 位小数的字符串，如 "0.014000"
    latency_ms: int
    status: RunStatus

class TemplateCreate(BaseModel):
    content: str = Field(min_length=1)

class TemplateVersion(BaseModel):
    name: str
    version: int
    content: str
    created_at: str

class StreamEvent(BaseModel):                        # 每个 SSE 事件的 data 行
    run_id: str
    seq_id: int                                      # 同一 run 内从 1 起逐个加 1
    event: Literal[
        "run.start", "run.cancelling", "run.complete", "run.fail", "run.cancel",
        "model.start", "model.delta", "model.end", "tool.start", "tool.end",
    ]
    data: dict[str, Any]
