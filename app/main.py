from contextlib import asynccontextmanager
from dataclasses import dataclass

import anthropic
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.api.routes import router
from app.config import Settings
from app.db import create_tables, make_engine, make_sessionmaker
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.fake_provider import FakeProvider
from app.llm.fallback import FallbackLLM
from app.services.chat import ChatService
from app.services.locks import RedisLock
from app.services.rate_limit import RateLimiter


@dataclass
class Container:
    """Everything the app needs, built in one place. Tests build their own with fakes."""

    engine: AsyncEngine
    redis: Redis
    chat: ChatService
    rate_limiter: RateLimiter


def build_llm(settings: Settings) -> FallbackLLM:
    if settings.llm_provider == "fake":
        providers = [FakeProvider(delay_s=0.05)]
    else:
        # max_retries=1: one quick SDK retry on the same model, then FallbackLLM moves on.
        # The SDK default (2 retries with backoff) plus failover would make worst-case latency long.
        client = anthropic.AsyncAnthropic(max_retries=1)
        common = dict(
            effort=settings.effort, max_tokens=settings.max_output_tokens, timeout_s=settings.provider_timeout_s
        )
        providers = [
            AnthropicProvider(client, settings.primary_model, **common),
            AnthropicProvider(client, settings.fallback_model, **common),
        ]
    return FallbackLLM(
        providers, failure_threshold=settings.breaker_failure_threshold, cooldown_s=settings.breaker_cooldown_s
    )


async def build_container(settings: Settings) -> Container:
    engine = make_engine(settings.database_url)
    await create_tables(engine)
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    chat = ChatService(
        make_sessionmaker(engine),
        build_llm(settings),
        RedisLock(redis, settings.lock_ttl_s),
        system_prompt=settings.system_prompt,
        history_limit=settings.history_limit,
    )
    return Container(engine, redis, chat, RateLimiter(redis, settings.rate_limit_per_minute))


def create_app(container: Container | None = None, settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owned = container is None
        app.state.container = container or await build_container(settings or Settings())
        try:
            yield
        finally:
            if owned:
                await app.state.container.redis.aclose()
                await app.state.container.engine.dispose()

    app = FastAPI(title="chatrelay", lifespan=lifespan)
    if container is not None:
        app.state.container = container  # lets tests skip the lifespan
    app.include_router(router)

    @app.get("/healthz")
    async def healthz():
        c = app.state.container
        async with c.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        await c.redis.ping()
        return {"status": "ok"}

    @app.get("/metrics")
    async def prometheus_metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
