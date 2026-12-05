import time
import uuid
from collections.abc import Callable

from redis.asyncio import Redis


class RateLimiter:
    """Sliding-window rate limiter backed by a Redis sorted set.

    Each request adds a member scored by its timestamp. Members older than the window are
    removed, and the remaining count is compared with the limit.

    Why a sliding window and not a fixed one (INCR per minute): a fixed window lets a client
    send 2x the limit across a minute boundary (59s and 61s). A sliding window doesn't.
    Cost: O(log n) per request and one set entry per request.

    The four commands run in a MULTI/EXEC transaction, so concurrent requests from the same
    user (even on different app instances) can't interleave between the cleanup and the count.

    Rejected attempts are recorded too, so a client that keeps hammering stays blocked
    instead of getting a free request every few seconds. That's a deliberate choice.
    """

    def __init__(self, redis: Redis, limit: int, window_s: float = 60.0, clock: Callable[[], float] = time.time):
        self._redis = redis
        self._limit = limit
        self._window_s = window_s
        self._clock = clock

    async def allow(self, key: str) -> bool:
        now = self._clock()
        redis_key = f"ratelimit:{key}"
        member = f"{now}:{uuid.uuid4().hex}"  # unique, so two requests in the same microsecond both count
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.zremrangebyscore(redis_key, 0, now - self._window_s)
            pipe.zadd(redis_key, {member: now})
            pipe.zcard(redis_key)
            pipe.expire(redis_key, int(self._window_s) + 1)  # idle keys clean themselves up
            _, _, count, _ = await pipe.execute()
        return count <= self._limit
