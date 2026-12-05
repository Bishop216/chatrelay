import json

import pytest
from fakeredis import FakeAsyncRedis
from httpx import ASGITransport, AsyncClient
from sqlalchemy.pool import StaticPool

from app.db import create_tables, make_engine, make_sessionmaker
from app.llm.fake_provider import FakeProvider
from app.llm.fallback import FallbackLLM
from app.main import Container, create_app
from app.services.chat import ChatService
from app.services.locks import RedisLock
from app.services.rate_limit import RateLimiter


async def make_container(providers, *, database_url="sqlite+aiosqlite://", redis=None, rate_limit=100) -> Container:
    kwargs = (
        {"poolclass": StaticPool, "connect_args": {"check_same_thread": False}}
        if database_url.startswith("sqlite")
        else {}
    )
    engine = make_engine(database_url, **kwargs)
    await create_tables(engine)
    redis = redis or FakeAsyncRedis(decode_responses=True)
    chat = ChatService(
        make_sessionmaker(engine),
        FallbackLLM(providers),
        RedisLock(redis, ttl_s=30),
        system_prompt="test",
        history_limit=10,
    )
    return Container(engine, redis, chat, RateLimiter(redis, rate_limit))


@pytest.fixture
def make_client():
    """Builds an HTTP client for an app wired with the given fake providers."""
    created = []

    async def factory(providers=None, **kwargs) -> tuple[AsyncClient, Container]:
        container = await make_container(providers or [FakeProvider()], **kwargs)
        client = AsyncClient(transport=ASGITransport(app=create_app(container)), base_url="http://test")
        created.append((client, container))
        return client, container

    yield factory


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events
