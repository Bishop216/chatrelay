import uuid

from redis.asyncio import Redis

# Delete the key only if it still holds OUR token. Doing GET then DEL from Python would be a race:
# the lock could expire and be taken by someone else between the two commands, and we'd delete
# their lock. A Lua script runs atomically inside Redis, so nothing can happen in between.
_RELEASE = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
end
return 0
"""


class LockBusy(Exception):
    pass


class RedisLock:
    """A distributed lock: works across processes and app instances, unlike asyncio.Lock.

    acquire: SET key token NX PX ttl. NX makes it atomic (only one caller can create the key),
             PX makes it expire, so a crashed holder can't block the key forever.
    release: compare-and-delete in Lua (see _RELEASE).
    """

    def __init__(self, redis: Redis, ttl_s: int):
        self._redis = redis
        self._ttl_ms = ttl_s * 1000

    async def acquire(self, key: str) -> str:
        token = uuid.uuid4().hex
        if not await self._redis.set(f"lock:{key}", token, nx=True, px=self._ttl_ms):
            raise LockBusy(key)
        return token

    async def release(self, key: str, token: str) -> bool:
        return bool(await self._redis.eval(_RELEASE, 1, f"lock:{key}", token))
