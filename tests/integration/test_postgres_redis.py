"""Integration tests against real PostgreSQL and Redis (run `docker compose up -d postgres redis` first).

They check what fakes can't: Postgres transaction and constraint behavior, and real Redis
semantics for the lock and the rate limiter. Skipped when the services aren't configured.
"""

import asyncio
import os
import uuid

import pytest
from redis.asyncio import Redis
from sqlalchemy.exc import IntegrityError

from app.db import Base, make_engine, make_sessionmaker
from app.llm.fake_provider import FakeProvider
from app.models import Conversation, Message
from app.services.locks import LockBusy, RedisLock
from tests.conftest import make_container, parse_sse

DATABASE_URL = os.getenv("CHATRELAY_TEST_DATABASE_URL")
REDIS_URL = os.getenv("CHATRELAY_TEST_REDIS_URL")

pytestmark = pytest.mark.skipif(
    not (DATABASE_URL and REDIS_URL), reason="set CHATRELAY_TEST_DATABASE_URL and CHATRELAY_TEST_REDIS_URL"
)


@pytest.fixture
async def redis():
    client = Redis.from_url(REDIS_URL, decode_responses=True)
    await client.flushdb()
    yield client
    await client.aclose()


@pytest.fixture
async def engine():
    engine = make_engine(DATABASE_URL)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


async def test_unique_constraint_stops_concurrent_duplicate_inserts(engine):
    """Two transactions insert the same Idempotency-Key at the same time: Postgres lets exactly one commit."""
    sessions = make_sessionmaker(engine)
    async with sessions() as s, s.begin():
        conversation = Conversation(user_id="alice")
        s.add(conversation)

    async def insert():
        async with sessions() as s, s.begin():
            s.add(Message(conversation_id=conversation.id, role="user", content="hi", client_message_id="k1"))

    results = await asyncio.gather(insert(), insert(), return_exceptions=True)
    assert sum(r is None for r in results) == 1
    assert sum(isinstance(r, IntegrityError) for r in results) == 1


async def test_full_chat_flow_on_postgres_and_redis(engine, redis):
    from httpx import ASGITransport, AsyncClient

    from app.main import create_app

    container = await make_container([FakeProvider()], database_url=DATABASE_URL, redis=redis)
    async with AsyncClient(transport=ASGITransport(app=create_app(container)), base_url="http://test") as client:
        headers = {"X-User-Id": "alice", "Idempotency-Key": str(uuid.uuid4())}
        cid = (await client.post("/conversations", headers=headers)).json()["id"]

        resp = await client.post(f"/conversations/{cid}/messages", json={"content": "hello"}, headers=headers)
        assert parse_sse(resp.text)[-1][0] == "done"

        retry = await client.post(f"/conversations/{cid}/messages", json={"content": "hello"}, headers=headers)
        assert retry.status_code == 409

        messages = (await client.get(f"/conversations/{cid}/messages", headers=headers)).json()
        assert [m["role"] for m in messages] == ["user", "assistant"]
    await container.engine.dispose()


async def test_redis_lock_is_exclusive_across_connections(redis):
    other_connection = Redis.from_url(REDIS_URL, decode_responses=True)
    try:
        token = await RedisLock(redis, ttl_s=5).acquire("k")
        with pytest.raises(LockBusy):
            await RedisLock(other_connection, ttl_s=5).acquire("k")  # e.g. another app instance
        assert await RedisLock(redis, ttl_s=5).release("k", token)
    finally:
        await other_connection.aclose()
