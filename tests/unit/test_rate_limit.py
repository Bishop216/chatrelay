import asyncio

from fakeredis import FakeAsyncRedis

from app.services.rate_limit import RateLimiter


async def test_allows_up_to_limit_then_blocks():
    limiter = RateLimiter(FakeAsyncRedis(), limit=3, window_s=60, clock=lambda: 1000.0)
    results = [await limiter.allow("user:1") for _ in range(4)]
    assert results == [True, True, True, False]


async def test_users_are_limited_independently():
    limiter = RateLimiter(FakeAsyncRedis(), limit=1, window_s=60, clock=lambda: 1000.0)
    assert await limiter.allow("user:1")
    assert await limiter.allow("user:2")
    assert not await limiter.allow("user:1")


async def test_window_slides():
    now = [1000.0]
    limiter = RateLimiter(FakeAsyncRedis(), limit=2, window_s=60, clock=lambda: now[0])
    assert await limiter.allow("u")
    now[0] = 1030.0
    assert await limiter.allow("u")
    now[0] = 1061.0  # the t=1000 request has left the window; only t=1030 remains
    assert await limiter.allow("u")
    assert not await limiter.allow("u")


async def test_rejected_attempts_count_so_hammering_keeps_a_client_blocked():
    now = [1000.0]
    limiter = RateLimiter(FakeAsyncRedis(), limit=1, window_s=60, clock=lambda: now[0])
    assert await limiter.allow("u")
    now[0] = 1050.0
    assert not await limiter.allow("u")  # rejected, but recorded at t=1050
    now[0] = 1061.0  # t=1000 expired, yet the t=1050 attempt is still in the window
    assert not await limiter.allow("u")
    now[0] = 1200.0  # a client that backs off for a full window gets through
    assert await limiter.allow("u")


async def test_concurrent_requests_never_exceed_limit():
    limiter = RateLimiter(FakeAsyncRedis(), limit=5, window_s=60, clock=lambda: 1000.0)
    results = await asyncio.gather(*(limiter.allow("u") for _ in range(20)))
    assert sum(results) == 5
