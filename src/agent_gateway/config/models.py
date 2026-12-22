from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RetryConfig(BaseModel):
    max_attempts: int = Field(default=3, ge=1, le=3)        # 每个模型每轮的尝试次数
    backoff_base_ms: int = Field(default=500, ge=0)   # 第 n 次重试前等待 base * 2^(n-1) 毫秒
    timeout_seconds: float = Field(default=60, gt=0)  # 一次上游调用的超时


class RateLimitConfig(BaseModel):
    requests: int = Field(default=60, ge=1)
    window_seconds: int = Field(default=60, ge=1)


class ModelRegistration(BaseModel):
    provider: Literal["anthropic", "openai", "fake"]
    upstream_model: str
    input_usd_per_mtok: Decimal = Field(ge=0)
    output_usd_per_mtok: Decimal = Field(ge=0)
    max_output_tokens: int = Field(default=16000, ge=1)
    fallback_model: str | None = None
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)


class GatewayConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retry: RetryConfig = RetryConfig()
    max_rounds: Literal[3] = 3                        # 循环上限，本需求固定为 3
    default_model: str
    models: dict[str, ModelRegistration]
