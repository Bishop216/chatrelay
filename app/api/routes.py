import json
import uuid
from collections.abc import AsyncIterator
from datetime import datetime

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app import metrics
from app.services.chat import ChatService, ConversationNotFound, DuplicateMessage, NothingToRegenerate, PreparedTurn
from app.services.locks import LockBusy
from app.services.rate_limit import RateLimiter

router = APIRouter()


class ConversationOut(BaseModel):
    id: uuid.UUID


class MessageIn(BaseModel):
    content: str = Field(min_length=1, max_length=8000)


class MessageOut(BaseModel):
    id: uuid.UUID
    role: str
    content: str
    status: str
    model: str | None
    error: str | None
    created_at: datetime


def get_user_id(x_user_id: str = Header(min_length=1, max_length=64)) -> str:
    # Stand-in for real authentication (e.g. a JWT validated by a gateway). Kept minimal on purpose.
    return x_user_id


def get_chat(request: Request) -> ChatService:
    return request.app.state.container.chat


def get_rate_limiter(request: Request) -> RateLimiter:
    return request.app.state.container.rate_limiter


@router.post("/conversations", status_code=status.HTTP_201_CREATED, response_model=ConversationOut)
async def create_conversation(user_id: str = Depends(get_user_id), chat: ChatService = Depends(get_chat)):
    conversation = await chat.create_conversation(user_id)
    return ConversationOut(id=conversation.id)


@router.get("/conversations/{conversation_id}/messages", response_model=list[MessageOut])
async def list_messages(
    conversation_id: uuid.UUID, user_id: str = Depends(get_user_id), chat: ChatService = Depends(get_chat)
):
    try:
        messages = await chat.list_messages(conversation_id, user_id)
    except ConversationNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "conversation not found") from None
    return [MessageOut.model_validate(m, from_attributes=True) for m in messages]


@router.post("/conversations/{conversation_id}/messages")
async def send_message(
    conversation_id: uuid.UUID,
    body: MessageIn,
    user_id: str = Depends(get_user_id),
    idempotency_key: str | None = Header(default=None, max_length=64),
    chat: ChatService = Depends(get_chat),
    limiter: RateLimiter = Depends(get_rate_limiter),
):
    """Send a user message; the assistant's reply streams back as Server-Sent Events.

    Events: `delta` {text}  ...  then exactly one of `done` {message_id, model} or `error` {code, message_id}.
    """
    if not await limiter.allow(f"user:{user_id}"):
        metrics.RATE_LIMITED.inc()
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "rate limit exceeded", headers={"Retry-After": "60"})

    try:
        turn = await chat.prepare_turn(conversation_id, user_id, body.content, idempotency_key)
    except ConversationNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "conversation not found") from None
    except LockBusy:
        metrics.CONVERSATION_BUSY.inc()
        raise HTTPException(
            status.HTTP_409_CONFLICT, "a reply is already being generated in this conversation"
        ) from None
    except DuplicateMessage as e:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            {"detail": "duplicate Idempotency-Key", "message_id": str(e.message_id) if e.message_id else None},
        ) from None

    return _stream(chat, turn)


@router.post("/conversations/{conversation_id}/regenerate")
async def regenerate(
    conversation_id: uuid.UUID,
    user_id: str = Depends(get_user_id),
    chat: ChatService = Depends(get_chat),
    limiter: RateLimiter = Depends(get_rate_limiter),
):
    """Retry the latest reply after an `error` event or a dropped connection.

    Answers the already-stored user message again instead of storing it twice.
    409 if a reply is in progress, or if the latest reply already completed.
    """
    if not await limiter.allow(f"user:{user_id}"):  # a retry is still a model call: same budget
        metrics.RATE_LIMITED.inc()
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "rate limit exceeded", headers={"Retry-After": "60"})

    try:
        turn = await chat.prepare_regenerate(conversation_id, user_id)
    except ConversationNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "conversation not found") from None
    except LockBusy:
        metrics.CONVERSATION_BUSY.inc()
        raise HTTPException(
            status.HTTP_409_CONFLICT, "a reply is already being generated in this conversation"
        ) from None
    except NothingToRegenerate:
        raise HTTPException(status.HTTP_409_CONFLICT, "the latest message already has a complete reply") from None

    return _stream(chat, turn)


def _stream(chat: ChatService, turn: PreparedTurn) -> StreamingResponse:
    return StreamingResponse(
        _sse(chat.stream_turn(turn)),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # no proxy buffering
    )


async def _sse(events: AsyncIterator[dict]) -> AsyncIterator[str]:
    async for event in events:
        yield f"event: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"
