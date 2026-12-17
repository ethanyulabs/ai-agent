from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from agent_gateway.api.schemas import RunRecord, RunStatus, Trace
from agent_gateway.config.models import ModelRegistration
from agent_gateway.providers.base import Usage


@dataclass
class TraceRecorder:
    model: str
    last_called_model: str | None = None
    provider_missing: bool = False
    attempts: int = 0
    rounds: int = 0
    fallback_used: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cost: Decimal = Decimal(0)

    def record_usage(self, model: ModelRegistration, usage: Usage) -> None:
        self.rounds += 1
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.cost += (
            usage.input_tokens * model.input_usd_per_mtok + usage.output_tokens * model.output_usd_per_mtok
        ) / 1_000_000

    def snapshot(self, run: RunRecord, status: RunStatus, latency_ms: int) -> Trace:
        return Trace(
            trace_id=run.trace_id,
            run_id=run.run_id,
            agent=run.agent,
            model=self.last_called_model or self.model,
            status=status,
            fallback_used=self.fallback_used,
            attempts=self.attempts,
            rounds=self.rounds,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            latency_ms=latency_ms,
            cost_usd=self.cost.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP),
        )
