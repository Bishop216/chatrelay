import pytest

from app.llm.base import ChatTurn, ProviderError
from app.llm.fake_provider import FakeProvider
from app.llm.fallback import FallbackLLM

HISTORY = [ChatTurn("user", "hello there")]
OUTAGE = ProviderError("overloaded", code="provider_unavailable", retryable=True)
BAD_REQUEST = ProviderError("bad request", code="provider_rejected_400", retryable=False)


async def collect(llm: FallbackLLM) -> list:
    return [d async for d in llm.stream_reply("sys", HISTORY)]


async def test_primary_serves_when_healthy():
    primary, secondary = FakeProvider("primary"), FakeProvider("secondary")
    deltas = await collect(FallbackLLM([primary, secondary]))
    assert "".join(d.text for d in deltas) == "Echo: hello there"
    assert {d.provider for d in deltas} == {"primary"}
    assert secondary.calls == 0


async def test_fails_over_when_primary_fails_before_first_chunk():
    primary = FakeProvider("primary", fail_with=OUTAGE, fail_after_chunks=0)
    secondary = FakeProvider("secondary")
    deltas = await collect(FallbackLLM([primary, secondary]))
    assert {d.provider for d in deltas} == {"secondary"}


async def test_no_failover_after_text_was_sent():
    # Switching models mid-answer would stitch two different replies together.
    primary = FakeProvider("primary", fail_with=OUTAGE, fail_after_chunks=1)
    secondary = FakeProvider("secondary")
    llm = FallbackLLM([primary, secondary])
    received = []
    with pytest.raises(ProviderError):
        async for d in llm.stream_reply("sys", HISTORY):
            received.append(d)
    assert len(received) == 1
    assert secondary.calls == 0


async def test_non_retryable_error_is_not_failed_over():
    primary = FakeProvider("primary", fail_with=BAD_REQUEST)
    secondary = FakeProvider("secondary")
    with pytest.raises(ProviderError) as exc:
        await collect(FallbackLLM([primary, secondary]))
    assert exc.value.code == "provider_rejected_400"
    assert secondary.calls == 0


async def test_raises_last_error_when_every_provider_fails():
    llm = FallbackLLM([FakeProvider("a", fail_with=OUTAGE), FakeProvider("b", fail_with=OUTAGE)])
    with pytest.raises(ProviderError) as exc:
        await collect(llm)
    assert exc.value.retryable


async def test_breaker_opens_after_threshold_and_skips_provider():
    now = [0.0]
    primary = FakeProvider("primary", fail_with=OUTAGE)
    secondary = FakeProvider("secondary")
    llm = FallbackLLM([primary, secondary], failure_threshold=2, cooldown_s=30, clock=lambda: now[0])

    await collect(llm)
    await collect(llm)
    assert llm.is_open("primary")

    await collect(llm)  # primary is skipped entirely: no timeout paid
    assert primary.calls == 2


async def test_breaker_half_opens_after_cooldown():
    now = [0.0]
    primary = FakeProvider("primary", fail_with=OUTAGE)
    llm = FallbackLLM([primary, FakeProvider("secondary")], failure_threshold=1, cooldown_s=30, clock=lambda: now[0])
    await collect(llm)
    assert llm.is_open("primary")

    now[0] = 31.0
    assert not llm.is_open("primary")  # one trial request is allowed through
    await collect(llm)
    assert primary.calls == 2


async def test_success_resets_failure_count():
    now = [0.0]
    flaky = FakeProvider("primary", fail_with=OUTAGE)
    llm = FallbackLLM([flaky, FakeProvider("secondary")], failure_threshold=2, clock=lambda: now[0])
    await collect(llm)  # 1 failure
    flaky._fail_with = None
    await collect(llm)  # success resets
    flaky._fail_with = OUTAGE
    await collect(llm)  # 1 failure again, below threshold
    assert not llm.is_open("primary")
