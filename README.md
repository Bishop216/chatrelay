# chatrelay

A streaming LLM chat backend: async Python (FastAPI, asyncio), PostgreSQL via SQLAlchemy, Redis, and
Claude through the Anthropic API. The focus is the production engineering around the model call,
not the model itself: what happens when the provider is slow or down, when a client retries or
disconnects, or when two requests race on the same conversation.

## Architecture

```mermaid
flowchart LR
    C[Client] -- "POST /conversations/{id}/messages<br/>(SSE stream back)" --> API[FastAPI]
    API --> RL[Rate limiter<br/>Redis sorted set]
    API --> LK[Conversation lock<br/>Redis SET NX PX]
    API --> CS[ChatService]
    CS --> PG[(PostgreSQL<br/>conversations, messages)]
    CS --> FB[FallbackLLM<br/>circuit breaker per provider]
    FB --> P1[Claude Opus 5.5<br/>primary]
    FB -. "fails before first token" .-> P2[Claude Sonnet 5.5<br/>fallback]
    API --> M[/metrics<br/>Prometheus/]
```

**One chat turn:**
1. Rate limit check per user (429 + `Retry-After` when exceeded).
2. Take the conversation lock (409 if a reply is already being generated).
3. In one transaction: check ownership, check the `Idempotency-Key`, save the user message.
4. Load the last N completed messages as context.
5. Stream the reply from the first healthy provider, forwarding each chunk as an SSE `delta` event.
6. Save the assistant message (complete, failed or interrupted), release the lock, and send `done` or `error`.

## Design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| **Fail over only before the first token** | Once text has reached the user, switching models would stitch two different answers together. | A mid-stream failure becomes an `error` event; the client retries the turn. |
| **Circuit breaker per provider** | Without it, every request during an outage pays the full timeout before failing over. After 3 consecutive failures the provider is skipped for 30 s, then one trial request is let through (half-open). | Breaker state is per process. With many instances, each one learns about an outage separately; sharing state in Redis is the next step. |
| **Retryable vs non-retryable errors** | Overload, 5xx, timeouts and network errors are provider problems, so another provider may succeed. A 4xx or a refusal is about the request; retrying elsewhere is pointless or wrong. | Needs care to classify SDK exceptions most-specific-first (`OverloadedError` is an `APIStatusError`). |
| **Server-side refusal fallback** (`fallbacks: "default"`) | If Claude declines on policy grounds, the API itself re-runs the request on a recommended fallback model in the same call. It complements the outage failover, which the API does not cover. | Beta header; the final `stop_reason` must still be checked. |
| **SDK `max_retries=1`** | One quick retry on the same model, then fail over. The default retries plus failover would make worst-case latency long. | Slightly more failovers on short blips. |
| **Distributed per-conversation lock** (Redis `SET NX PX` + Lua compare-and-delete release) | Two concurrent messages would read the same history, call the model twice and save answers in arbitrary order. `asyncio.Lock` would only work within one process. | Clients must handle 409. The TTL must outlive the slowest turn (see below). |
| **Lock release in Lua** | `GET` then `DEL` from Python is a race: the lock can expire and be taken by another request in between, and we'd delete *their* lock. The script runs atomically inside Redis. | — |
| **Idempotency key + unique constraint** | A client retrying after a network error must not create a duplicate message. The check-then-insert is backed by a `UNIQUE (conversation_id, client_message_id)` constraint, so even a race that slips past the check fails at the database. | Duplicate retries get 409 with the original message id instead of a replay of the stream. |
| **Sliding-window rate limit** (Redis sorted set in MULTI/EXEC) | A fixed window (INCR per minute) allows 2x the limit across a window boundary. The transaction stops concurrent requests interleaving between cleanup and count. | One set entry per request. Rejected attempts count too, deliberately, so a hammering client stays blocked. |
| **Two-phase turn** (`prepare_turn` / `stream_turn`) | Once streaming starts, HTTP status 200 is already sent. Everything that should be a proper status code (404, 409) happens before the stream; later failures become `error` events. | Two code paths for errors, by necessity. |
| **Failed/interrupted answers are stored but never sent back as context** | Keeps an audit trail without feeding the model half-sentences it never finished. | — |
| **Effort `low`** | Chat replies don't need deep reasoning; lower effort means lower latency and cost. Configurable. | Harder questions get shallower answers. |

### Concurrency notes
- The circuit-breaker dictionary is shared by all concurrent requests without a lock. That is safe because
  every read-modify-write happens between two `await`s: asyncio switches coroutines only at an `await`.
  With threads or multiple processes it would need a lock or an atomic store.
- On client disconnect, the save and the lock release run under `asyncio.shield`, so they complete even
  though the request task is being cancelled.

## Failure scenarios

| Scenario | Behavior | Covered by |
|---|---|---|
| Primary model overloaded / 5xx / timeout before first token | Fallback model answers; the client doesn't notice | `test_fails_over_when_primary_fails_before_first_chunk`, `test_failover_is_invisible_to_the_client` |
| Provider fails mid-answer | `error` event; partial text saved with status `failed` | `test_no_failover_after_text_was_sent`, `test_provider_failure_becomes_error_event_and_is_recorded` |
| User retries after a failed reply | `POST /regenerate` answers the stored user message again; it is not stored twice | `test_regenerate_after_failure_answers_without_duplicating_the_user_message` |
| Server crashed mid-turn (user message saved, no reply) | `POST /regenerate` answers it once the lock has expired | `test_regenerate_after_a_crash_left_the_message_unanswered` |
| Provider keeps failing | Breaker opens; requests skip it for 30 s | `test_breaker_opens_after_threshold_and_skips_provider` |
| Bad request / refusal | No failover; error reported | `test_non_retryable_error_is_not_failed_over` |
| Two messages at once in one conversation | Second gets 409 | `test_concurrent_messages_in_one_conversation_get_409` |
| Client retries the same request | 409 with the original message id; no duplicate | `test_retried_request_with_same_idempotency_key_is_rejected`, `test_unique_constraint_stops_concurrent_duplicate_inserts` |
| Client disconnects mid-stream | Partial answer saved as `interrupted`, lock released | `test_client_disconnect_saves_partial_answer_and_releases_lock` |
| Process crashes while holding a lock | Lock expires after its TTL | `test_lock_expires_so_a_crashed_holder_cannot_block_forever` |
| Client floods requests | 429 with `Retry-After` | `test_rate_limit_returns_429_with_retry_after` |

**Known limit:** if a turn outlives the lock TTL (300 s), a second request could start while the first is still
running. The TTL is set well above the worst case (two providers × 60 s timeout); a production version would
extend the lock periodically while streaming (a "watchdog").

## Run it

```bash
# Everything in Docker, with the fake provider (no API key needed)
docker compose up --build
# With real Claude
ANTHROPIC_API_KEY=sk-ant-... CHATRELAY_LLM_PROVIDER=anthropic docker compose up --build
```

Try it:
```bash
CID=$(curl -s -X POST localhost:8000/conversations -H 'X-User-Id: alice' | python -c 'import sys,json;print(json.load(sys.stdin)["id"])')
curl -N -X POST localhost:8000/conversations/$CID/messages \
  -H 'X-User-Id: alice' -H 'Idempotency-Key: 1' -H 'Content-Type: application/json' \
  -d '{"content": "Explain idempotency in one sentence."}'
curl localhost:8000/conversations/$CID/messages -H 'X-User-Id: alice'
curl localhost:8000/metrics | grep chatrelay_
```

### Retrying a failed reply
When a stream ends with an `error` event (or the connection drops), the client calls:
```bash
curl -N -X POST localhost:8000/conversations/$CID/regenerate -H 'X-User-Id: alice'
```
It answers the latest user message again instead of re-sending it, so the question isn't stored twice. It
returns 409 if a reply is already in progress or the latest reply already completed (it's a retry, not a
"re-roll the answer" feature), and it counts against the same rate limit as a normal message.

## Tests

```bash
pip install -e ".[dev]"   # or install the dependency lists from pyproject.toml
pytest                    # unit + functional (in-memory SQLite and fake Redis)

docker compose up -d postgres redis
CHATRELAY_TEST_DATABASE_URL=postgresql+asyncpg://chat:chat@localhost:55432/chat \
CHATRELAY_TEST_REDIS_URL=redis://localhost:56379/0 pytest   # + integration against real services
```

- **Unit:** failover rules, circuit breaker (with an injected clock), rate limiter, lock, and the Anthropic provider run through the real SDK with a mocked HTTP layer (request shape, refusal and error classification; no network, no cost).
- **Functional:** the HTTP API end to end with fake providers: streaming, ownership, failover, failures, 409s, 429s, disconnects.
- **Integration:** real PostgreSQL (unique constraint under a real concurrent race) and real Redis (lock across connections).

CI (GitHub Actions) runs lint and all three suites against Postgres and Redis service containers, then builds the Docker image.

## Next steps
- Alembic migrations instead of `create_all`.
- Real authentication (JWT) instead of the `X-User-Id` header.
- Trim context by token count (`count_tokens`) rather than by message count; prompt caching for long conversations.
- Extend the lock while streaming (watchdog), and share breaker state across instances via Redis.
- OpenTelemetry tracing; a Helm chart for Kubernetes.
