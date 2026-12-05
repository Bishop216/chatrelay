import asyncio

import pytest
from fakeredis import FakeAsyncRedis

from app.services.locks import LockBusy, RedisLock


async def test_second_acquire_fails_until_release():
    lock = RedisLock(FakeAsyncRedis(decode_responses=True), ttl_s=30)
    token = await lock.acquire("k")
    with pytest.raises(LockBusy):
        await lock.acquire("k")
    assert await lock.release("k", token)
    await lock.acquire("k")


async def test_release_with_wrong_token_does_not_delete_someone_elses_lock():
    lock = RedisLock(FakeAsyncRedis(decode_responses=True), ttl_s=30)
    await lock.acquire("k")
    assert not await lock.release("k", "not-my-token")
    with pytest.raises(LockBusy):
        await lock.acquire("k")


async def test_only_one_of_many_concurrent_acquires_wins():
    lock = RedisLock(FakeAsyncRedis(decode_responses=True), ttl_s=30)
    results = await asyncio.gather(*(lock.acquire("k") for _ in range(10)), return_exceptions=True)
    assert sum(isinstance(r, str) for r in results) == 1
    assert sum(isinstance(r, LockBusy) for r in results) == 9


async def test_lock_expires_so_a_crashed_holder_cannot_block_forever():
    redis = FakeAsyncRedis(decode_responses=True)
    lock = RedisLock(redis, ttl_s=30)
    await lock.acquire("k")
    assert 0 < await redis.pttl("lock:k") <= 30_000
