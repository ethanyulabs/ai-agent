from asyncio import CancelledError, Event

from .base import ModelResult, ProviderError


class BlockedCall:
    def __init__(self, result: ModelResult):
        self.result = result
        self.entered = Event()
        self.release = Event()
        self.aborted = False

    async def complete(self) -> ModelResult:
        self.entered.set()
        try:
            await self.release.wait()
        except CancelledError:
            self.aborted = True
            raise
        return self.result


class FakeProvider:
    def __init__(self, script):
        self.script = iter(script)
        self.calls = []

    def _next(self, call):
        self.calls.append(call.model_copy(deep=True))
        item = next(self.script)
        if isinstance(item, ProviderError):
            raise item
        return item

    async def complete(self, call):
        item = self._next(call)
        return await item.complete() if isinstance(item, BlockedCall) else item

    async def stream(self, call):
        item = self._next(call)
        if isinstance(item, ModelResult):
            yield item
            return
        for event in item:
            if isinstance(event, ProviderError):
                raise event
            yield await event.complete() if isinstance(event, BlockedCall) else event
