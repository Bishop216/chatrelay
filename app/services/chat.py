import asyncio
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.llm.base import ChatTurn, ProviderError
from app.llm.fallback import FallbackLLM
from app.models import Conversation, Message, MessageStatus
from app.services.locks import RedisLock


class ConversationNotFound(Exception):
    pass


class NothingToRegenerate(Exception):
    pass


class DuplicateMessage(Exception):
    def __init__(self, message_id: uuid.UUID | None):
        super().__init__(f"duplicate message {message_id}")
        self.message_id = message_id


@dataclass
class PreparedTurn:
    conversation_id: uuid.UUID
    user_message_id: uuid.UUID
    history: list[ChatTurn]
    lock_key: str
    lock_token: str


class ChatService:
    """One chat turn = user message in, streamed assistant reply out, both persisted.

    A turn is split in two phases because of how HTTP streaming works:

    prepare_turn  runs BEFORE the response starts, so its failures can still become proper
                  HTTP status codes (404 unknown conversation, 409 busy/duplicate).
    stream_turn   runs WHILE the response streams; by then the status code (200) is already
                  sent, so failures are reported as an `error` event inside the stream.

    The per-conversation lock is taken in prepare_turn and released when stream_turn ends.
    Why lock at all: two concurrent messages in one conversation would both read the same
    history, both call the model, and the two answers would be saved in arbitrary order,
    leaving a conversation that never happened. One reply in progress per conversation
    avoids that (the second request gets 409 and the client retries).
    """

    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        llm: FallbackLLM,
        lock: RedisLock,
        *,
        system_prompt: str,
        history_limit: int,
    ):
        self._sessions = sessions
        self._llm = llm
        self._lock = lock
        self._system_prompt = system_prompt
        self._history_limit = history_limit

    async def create_conversation(self, user_id: str) -> Conversation:
        async with self._sessions() as session, session.begin():
            conversation = Conversation(user_id=user_id)
            session.add(conversation)
        return conversation

    async def list_messages(self, conversation_id: uuid.UUID, user_id: str) -> list[Message]:
        async with self._sessions() as session:
            await self._get_owned_conversation(session, conversation_id, user_id)
            rows = await session.scalars(
                select(Message).where(Message.conversation_id == conversation_id).order_by(Message.created_at)
            )
            return list(rows)

    async def prepare_turn(
        self, conversation_id: uuid.UUID, user_id: str, content: str, client_message_id: str | None
    ) -> PreparedTurn:
        lock_key = f"conversation:{conversation_id}"
        token = await self._lock.acquire(lock_key)  # raises LockBusy -> 409
        try:
            try:
                async with self._sessions() as session, session.begin():
                    await self._get_owned_conversation(session, conversation_id, user_id)
                    if client_message_id:
                        existing = await session.scalar(
                            select(Message.id).where(
                                Message.conversation_id == conversation_id,
                                Message.client_message_id == client_message_id,
                            )
                        )
                        if existing is not None:
                            raise DuplicateMessage(existing)
                    message = Message(
                        conversation_id=conversation_id,
                        role="user",
                        content=content,
                        client_message_id=client_message_id,
                    )
                    session.add(message)
                    await session.flush()
            except IntegrityError as e:
                # The SELECT above found nothing, but a concurrent request inserted the same key
                # before us. Only possible if the lock expired; the unique constraint still holds.
                raise DuplicateMessage(None) from e
            history = await self._load_history(conversation_id)
        except BaseException:
            await self._lock.release(lock_key, token)
            raise
        return PreparedTurn(conversation_id, message.id, history, lock_key, token)

    async def prepare_regenerate(self, conversation_id: uuid.UUID, user_id: str) -> PreparedTurn:
        """Answer the latest user message again, without storing it a second time.

        This is the retry path after a failed or interrupted reply. Re-sending the text as a new
        message would store the user's question twice and show it twice in the history.

        Allowed only when the newest message is still unanswered: a failed or interrupted reply,
        or a user message with no reply at all (e.g. the server crashed mid-turn). A completed
        answer can't be regenerated, so the endpoint can't be used to re-roll answers at will.
        """
        lock_key = f"conversation:{conversation_id}"
        token = await self._lock.acquire(lock_key)  # same lock as a normal turn: never both at once
        try:
            async with self._sessions() as session:
                await self._get_owned_conversation(session, conversation_id, user_id)
                newest = await session.scalar(
                    select(Message)
                    .where(Message.conversation_id == conversation_id)
                    .order_by(Message.created_at.desc())
                    .limit(1)
                )
                if newest is None or (newest.role == "assistant" and newest.status == MessageStatus.COMPLETE):
                    raise NothingToRegenerate(conversation_id)
                last_user_id = await session.scalar(
                    select(Message.id)
                    .where(Message.conversation_id == conversation_id, Message.role == "user")
                    .order_by(Message.created_at.desc())
                    .limit(1)
                )
            history = await self._load_history(conversation_id)
            if last_user_id is None or not history or history[-1].role != "user":
                raise NothingToRegenerate(conversation_id)
        except BaseException:
            await self._lock.release(lock_key, token)
            raise
        return PreparedTurn(conversation_id, last_user_id, history, lock_key, token)

    async def stream_turn(self, turn: PreparedTurn) -> AsyncIterator[dict]:
        parts: list[str] = []
        state = {"provider": None, "status": MessageStatus.COMPLETE, "error": None}
        assistant_id = uuid.uuid4()
        try:
            async for delta in self._llm.stream_reply(self._system_prompt, turn.history):
                state["provider"] = delta.provider
                parts.append(delta.text)
                yield {"event": "delta", "data": {"text": delta.text}}
        except ProviderError as e:
            state["status"], state["error"] = MessageStatus.FAILED, e.code
        except (asyncio.CancelledError, GeneratorExit):
            # The client disconnected mid-stream. Keep the partial answer, marked as such.
            state["status"] = MessageStatus.INTERRUPTED
            raise
        finally:
            # shield(): if this task is being cancelled (client gone), the save and the lock
            # release still run to completion instead of being cancelled halfway.
            await asyncio.shield(self._finish(turn, assistant_id, "".join(parts), state))

        if state["status"] == MessageStatus.COMPLETE:
            yield {"event": "done", "data": {"message_id": str(assistant_id), "model": state["provider"]}}
        else:
            yield {"event": "error", "data": {"code": state["error"], "message_id": str(assistant_id)}}

    async def _finish(self, turn: PreparedTurn, assistant_id: uuid.UUID, content: str, state: dict) -> None:
        try:
            async with self._sessions() as session, session.begin():
                session.add(
                    Message(
                        id=assistant_id,
                        conversation_id=turn.conversation_id,
                        role="assistant",
                        content=content,
                        status=state["status"],
                        model=state["provider"],
                        error=state["error"],
                    )
                )
        finally:
            await self._lock.release(turn.lock_key, turn.lock_token)

    async def _load_history(self, conversation_id: uuid.UUID) -> list[ChatTurn]:
        async with self._sessions() as session:
            rows = list(
                await session.scalars(
                    select(Message)
                    .where(
                        Message.conversation_id == conversation_id,
                        # Failed and interrupted answers are kept for the record but never fed
                        # back to the model as if they had been said.
                        Message.status == MessageStatus.COMPLETE,
                        Message.content != "",
                    )
                    .order_by(Message.created_at.desc())
                    .limit(self._history_limit)
                )
            )
        rows.reverse()
        turns = [ChatTurn(m.role, m.content) for m in rows]
        while turns and turns[0].role != "user":  # the API requires the first message to be from the user
            turns.pop(0)
        return turns

    @staticmethod
    async def _get_owned_conversation(session: AsyncSession, conversation_id: uuid.UUID, user_id: str) -> Conversation:
        conversation = await session.scalar(
            select(Conversation).where(Conversation.id == conversation_id, Conversation.user_id == user_id)
        )
        if conversation is None:  # same answer for "doesn't exist" and "not yours": no id probing
            raise ConversationNotFound(conversation_id)
        return conversation
