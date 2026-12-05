import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass

from app import metrics
from app.llm.base import ChatTurn, LLMProvider, ProviderError


@dataclass(frozen=True)
class Delta:
    text: str
    provider: str  # which provider produced this chunk; stored with the assistant message


@dataclass
class _BreakerState:
    consecutive_failures: int = 0
    opened_at: float | None = None


class FallbackLLM:
    """Tries providers in order, with a circuit breaker per provider.

    Two rules shape this class:

    1. Fail over only BEFORE the first chunk. Once text has reached the user, switching to
       another model would stitch two different answers together, so a mid-stream failure
       is reported instead of retried.
    2. Skip providers whose breaker is open. After N consecutive retryable failures a
       provider is skipped for a cool-down period, so every request doesn't pay its timeout.

    The breaker state is shared by all concurrent requests. That is safe without a lock
    because every read-modify-write below happens between two `await`s: asyncio runs one
    coroutine at a time and only switches at an await, so no other request can interleave.
    (With threads, or with state in Redis shared across processes, it would need a lock or
    an atomic operation.)
    """

    def __init__(
        self,
        providers: Sequence[LLMProvider],
        *,
        failure_threshold: int = 3,
        cooldown_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not providers:
            raise ValueError("at least one provider is required")
        self._providers = list(providers)
        self._threshold = failure_threshold
        self._cooldown_s = cooldown_s
        self._clock = clock
        self._breakers = {p.name: _BreakerState() for p in self._providers}

    def is_open(self, name: str) -> bool:
        state = self._breakers[name]
        if state.opened_at is None:
            return False
        if self._clock() - state.opened_at >= self._cooldown_s:
            return False  # half-open: let one request through to test recovery
        return True

    def _record_success(self, name: str) -> None:
        self._breakers[name] = _BreakerState()

    def _record_failure(self, name: str) -> None:
        state = self._breakers[name]
        state.consecutive_failures += 1
        if state.consecutive_failures >= self._threshold:
            state.opened_at = self._clock()

    async def stream_reply(self, system: str, history: Sequence[ChatTurn]) -> AsyncIterator[Delta]:
        last_error: ProviderError | None = None
        candidates = [p for p in self._providers if not self.is_open(p.name)]
        if not candidates:
            raise ProviderError("all providers are cooling down", code="provider_unavailable", retryable=True)

        for provider in candidates:
            started = self._clock()
            sent_any = False
            try:
                async for text in provider.stream_reply(system, history):
                    if not sent_any:
                        metrics.LLM_TIME_TO_FIRST_TOKEN.labels(provider.name).observe(self._clock() - started)
                        sent_any = True
                    yield Delta(text=text, provider=provider.name)
            except ProviderError as e:
                last_error = e
                metrics.LLM_REQUESTS.labels(provider.name, e.code).inc()
                if e.retryable:
                    self._record_failure(provider.name)
                if sent_any or not e.retryable:
                    raise  # rule 1, or a request-level error another provider can't fix
                metrics.LLM_FAILOVERS.labels(provider.name).inc()
                continue
            self._record_success(provider.name)
            metrics.LLM_REQUESTS.labels(provider.name, "ok").inc()
            return

        assert last_error is not None
        raise last_error
