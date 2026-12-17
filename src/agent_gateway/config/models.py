from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field


class RetryConfig(BaseModel):
    max_attempts: int = Field(default=3, ge=1, le=3)        # 每个模型每轮的尝试次数
    backoff_base_ms: int = Field(default=500, ge=0)   # 第 n 次重试前等待 base * 2^(n-1) 毫秒
    timeout_seconds: float = Field(default=60, gt=0)  # 一次上游调用的超时

class ModelRegistration(BaseModel):                   # 模型注册
    provider: Literal["anthropic", "openai", "fake"]
    upstream_model: str
    input_usd_per_mtok: Decimal = Field(ge=0)
    output_usd_per_mtok: Decimal = Field(ge=0)
    max_output_tokens: int = Field(default=16000, ge=1)

class RateLimitConfig(BaseModel):                     # 限流配置
    requests: int = Field(default=60, ge=1)
    window_seconds: int = Field(default=60, ge=1)

class AgentConfig(BaseModel):
    model: str                                        # 必须是已注册的模型名
    fallback_model: str | None = None                 # 给了就必须已注册，且不等于 model
    tools: list[str] = []                             # 必须都是 Mock 工具里有的名字
    rate_limit: RateLimitConfig = RateLimitConfig()

class GatewayConfig(BaseModel):
    retry: RetryConfig = RetryConfig()
    max_rounds: Literal[3] = 3                        # 循环上限，本需求固定为 3
    models: dict[str, ModelRegistration]
    agents: dict[str, AgentConfig]
