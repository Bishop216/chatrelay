import asyncio
from collections.abc import AsyncIterator, Sequence

from app.llm.base import ChatTurn, ProviderError


class FakeProvider:
    """Deterministic provider for tests and for running the service without an API key.

    It echoes the last user message word by word, and can be told to fail
    before the first chunk or after N chunks, to exercise failure handling.
    """

    def __init__(
        self,
        name: str = "fake",
        *,
        reply: str | None = None,
        fail_with: ProviderError | None = None,
        fail_after_chunks: int = 0,
        delay_s: float = 0.0,
    ):
        self.name = name
        self.calls = 0
        self._reply = reply
        self._fail_with = fail_with
        self._fail_after = fail_after_chunks
        self._delay_s = delay_s

    async def stream_reply(self, system: str, history: Sequence[ChatTurn]) -> AsyncIterator[str]:
        self.calls += 1
        text = self._reply if self._reply is not None else f"Echo: {history[-1].content}"
        words = text.split(" ")
        for i, word in enumerate(words):
            if self._fail_with is not None and i == self._fail_after:
                raise self._fail_with
            if self._delay_s:
                await asyncio.sleep(self._delay_s)
            yield word if i == len(words) - 1 else word + " "
        if self._fail_with is not None and self._fail_after >= len(words):
            raise self._fail_with
