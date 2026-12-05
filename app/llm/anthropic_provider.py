from collections.abc import AsyncIterator, Sequence

import anthropic

from app.llm.base import ChatTurn, ProviderError


class AnthropicProvider:
    """Streams a reply from one Claude model through the official Anthropic SDK."""

    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        model: str,
        *,
        effort: str,
        max_tokens: int,
        timeout_s: float,
    ):
        self.name = model
        self._client = client
        self._model = model
        self._effort = effort
        self._max_tokens = max_tokens
        self._timeout_s = timeout_s

    async def stream_reply(self, system: str, history: Sequence[ChatTurn]) -> AsyncIterator[str]:
        try:
            async with self._client.beta.messages.stream(
                model=self._model,
                max_tokens=self._max_tokens,
                system=system,
                messages=[{"role": t.role, "content": t.content} for t in history],
                output_config={"effort": self._effort},
                # Server-side fallback: if the model declines on policy grounds, the API re-runs
                # the request on Anthropic's recommended fallback model inside the same call.
                # (It does NOT cover outages; FallbackLLM handles those.)
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                timeout=self._timeout_s,
            ) as stream:
                async for text in stream.text_stream:
                    yield text
                final = await stream.get_final_message()
        # Order matters: most specific first. Overloaded/RateLimit/InternalServer are all
        # APIStatusError subclasses, and APITimeoutError is an APIConnectionError subclass.
        except (anthropic.OverloadedError, anthropic.RateLimitError, anthropic.InternalServerError) as e:
            raise ProviderError(str(e), code="provider_unavailable", retryable=True) from e
        except anthropic.APIConnectionError as e:  # includes timeouts
            raise ProviderError(str(e), code="provider_unreachable", retryable=True) from e
        except anthropic.APIStatusError as e:  # 4xx: our request is wrong, another model won't help
            raise ProviderError(str(e), code=f"provider_rejected_{e.status_code}", retryable=False) from e

        # Checked after the stream: a refusal can arrive after some text was already sent.
        if final.stop_reason == "refusal":
            raise ProviderError("the model declined to answer", code="refused", retryable=False)
