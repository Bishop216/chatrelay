from prometheus_client import Counter, Histogram

LLM_REQUESTS = Counter("chatrelay_llm_requests_total", "LLM calls by provider and outcome", ["provider", "outcome"])
LLM_FAILOVERS = Counter(
    "chatrelay_llm_failovers_total",
    "Times a provider failed before its first chunk and the next one was tried",
    ["from_provider"],
)
LLM_TIME_TO_FIRST_TOKEN = Histogram(
    "chatrelay_llm_time_to_first_token_seconds",
    "Latency until the first streamed chunk",
    ["provider"],
    buckets=(0.25, 0.5, 1, 2, 4, 8, 16, 32),
)
RATE_LIMITED = Counter("chatrelay_rate_limited_total", "Requests rejected by the rate limiter")
CONVERSATION_BUSY = Counter(
    "chatrelay_conversation_busy_total", "Requests rejected because the conversation already had a reply in progress"
)
