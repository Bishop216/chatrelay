from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All settings come from environment variables prefixed with CHATRELAY_ (or a .env file).

    The Anthropic API key is read by the SDK itself from ANTHROPIC_API_KEY.
    """

    model_config = SettingsConfigDict(env_file=".env", env_prefix="CHATRELAY_", extra="ignore")

    database_url: str = "postgresql+asyncpg://chat:chat@localhost:5432/chat"
    redis_url: str = "redis://localhost:6379/0"

    # "anthropic" for real LLM calls, "fake" for local development and demos without an API key.
    llm_provider: str = "anthropic"
    primary_model: str = "claude-opus-5-5"
    # Used only when the primary model is unavailable (overloaded, 5xx, timeout) before any text was sent.
    fallback_model: str = "claude-sonnet-5-5"
    # Chat answers don't need deep reasoning; low effort keeps latency and cost down.
    effort: str = "low"
    max_output_tokens: int = 16000
    provider_timeout_s: float = 60.0

    system_prompt: str = "You are a friendly, concise assistant."
    history_limit: int = 30  # how many recent messages are sent to the model as context

    rate_limit_per_minute: int = 20
    # Must outlive the slowest possible turn (all providers timing out), or a second request
    # could take the lock while the first is still writing. See README "Failure scenarios".
    lock_ttl_s: int = 300

    breaker_failure_threshold: int = 3
    breaker_cooldown_s: float = 30.0
