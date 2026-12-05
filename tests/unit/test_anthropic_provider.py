"""AnthropicProvider against the real SDK, with the HTTP layer mocked: no network, no cost.

Checks the request we build and how API failures are classified.
"""

import json

import anthropic
import httpx2
import pytest

from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import ChatTurn, ProviderError


def sse(*events: dict) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def text_stream(chunks: list[str], stop_reason: str = "end_turn") -> bytes:
    return sse(
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 5, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        *({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": c}} for c in chunks),
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 3},
        },
        {"type": "message_stop"},
    )


def make_provider(handler) -> AnthropicProvider:
    client = anthropic.AsyncAnthropic(
        api_key="test-key",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return AnthropicProvider(client, "claude-opus-5-5", effort="low", max_tokens=1000, timeout_s=10)


async def collect(provider: AnthropicProvider) -> str:
    return "".join([c async for c in provider.stream_reply("be nice", [ChatTurn("user", "hi")])])


async def test_streams_text_and_sends_the_expected_request():
    seen = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["body"] = json.loads(request.content)
        seen["beta"] = request.headers.get("anthropic-beta")
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=text_stream(["Hel", "lo"]))

    assert await collect(make_provider(handler)) == "Hello"

    body = seen["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["system"] == "be nice"
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["output_config"] == {"effort": "low"}
    assert body["fallbacks"] == "default"
    assert body["stream"] is True
    assert "server-side-fallback-2026-07-01" in seen["beta"]


async def test_refusal_is_a_non_retryable_error():
    def handler(request):
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=text_stream([], stop_reason="refusal")
        )

    with pytest.raises(ProviderError) as exc:
        await collect(make_provider(handler))
    assert (exc.value.code, exc.value.retryable) == ("refused", False)


@pytest.mark.parametrize(
    ("status", "code", "retryable"),
    [
        (529, "provider_unavailable", True),  # overloaded
        (429, "provider_unavailable", True),  # rate limited
        (500, "provider_unavailable", True),
        (400, "provider_rejected_400", False),  # our request is wrong: another model won't help
        (401, "provider_rejected_401", False),
    ],
)
async def test_http_errors_are_classified(status, code, retryable):
    def handler(request):
        return httpx2.Response(status, json={"type": "error", "error": {"type": "x", "message": "boom"}})

    with pytest.raises(ProviderError) as exc:
        await collect(make_provider(handler))
    assert (exc.value.code, exc.value.retryable) == (code, retryable)


async def test_network_failure_is_retryable():
    def handler(request):
        raise httpx2.ConnectError("connection refused")

    with pytest.raises(ProviderError) as exc:
        await collect(make_provider(handler))
    assert (exc.value.code, exc.value.retryable) == ("provider_unreachable", True)
