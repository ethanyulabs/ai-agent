from asyncio import Lock
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil

from agent_gateway.config.models import RateLimitConfig
from agent_gateway.core.errors import GatewayError


@dataclass
class Window:
    end: float
    count: int = 0


class RateLimiter:
    def __init__(self, monotonic: Callable[[], float]):
        self.monotonic = monotonic
        self.windows: dict[tuple[str, str], Window] = {}
        self.lock = Lock()

    async def accept(self, key: tuple[str, str], config: RateLimitConfig) -> Window:
        async with self.lock:
            now = self.monotonic()
            window = self.windows.get(key)
            if window is None or now >= window.end:
                window = self.windows[key] = Window(now + config.window_seconds)
            if window.count >= config.requests:
                raise GatewayError(429, "rate_limited", "rate limit exceeded",
                                   headers={"Retry-After": str(max(1, ceil(window.end - now)))})
            window.count += 1
            return window

    async def release(self, key: tuple[str, str], window: Window) -> None:
        async with self.lock:
            if self.windows.get(key) is window:
                window.count -= 1
                if window.count == 0:
                    del self.windows[key]
