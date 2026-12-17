from collections.abc import AsyncGenerator

from anyio import CancelScope
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from agent_gateway.api.schemas import StreamEvent


def encode_event(event: StreamEvent) -> str:
    return f"id: {event.seq_id}\nevent: {event.event}\ndata: {event.model_dump_json()}\n\n"


class EventStreamResponse(StreamingResponse):
    def __init__(self, run_id: str, trace_id: str, events: AsyncGenerator[StreamEvent]):
        self.events = events
        super().__init__(self.encode(), media_type="text/event-stream", headers={
            "X-Run-Id": run_id, "X-Trace-Id": trace_id, "Cache-Control": "no-cache",
        })

    async def encode(self) -> AsyncGenerator[str]:
        yield encode_event(self.started)
        async for event in self.events:
            yield encode_event(event)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            # 在发送响应头之前挂起 started，连接即使在首帧前断开也会进入收尾。
            self.started = await anext(self.events)
            await super().__call__(scope, receive, send)
        finally:
            with CancelScope(shield=True):
                await self.events.aclose()
