from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ChatTurn:
    role: str  # "user" | "assistant"
    content: str


class ProviderError(Exception):
    """A provider could not produce an answer.

    retryable=True  -> the failure is about the provider (overload, 5xx, timeout, network),
                       so another provider may well succeed.
    retryable=False -> the failure is about the request (bad input, refusal, auth),
                       so trying another provider would fail the same way or must not happen.
    """

    def __init__(self, message: str, *, code: str, retryable: bool):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


class LLMProvider(Protocol):
    """One model behind one API. Implementations stream the reply as text chunks."""

    name: str

    def stream_reply(self, system: str, history: Sequence[ChatTurn]) -> AsyncIterator[str]: ...
