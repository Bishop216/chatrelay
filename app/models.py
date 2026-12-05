import uuid
from datetime import UTC, datetime

from sqlalchemy import DateTime, ForeignKey, Index, String, Text, UniqueConstraint, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


def utcnow() -> datetime:
    return datetime.now(UTC)


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class MessageStatus:
    COMPLETE = "complete"
    FAILED = "failed"  # the provider failed; content may be empty or partial
    INTERRUPTED = "interrupted"  # the client disconnected mid-stream; content is partial


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        # The hot query is "latest N messages of a conversation", so index exactly that.
        Index("ix_messages_conversation_created", "conversation_id", "created_at"),
        # Idempotency: a retried POST with the same Idempotency-Key can't create a second
        # user message, even when two retries race. The database is the final arbiter.
        UniqueConstraint("conversation_id", "client_message_id", name="uq_messages_idempotency"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    role: Mapped[str] = mapped_column(String(16))  # "user" | "assistant"
    content: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(16), default=MessageStatus.COMPLETE)
    client_message_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model: Mapped[str | None] = mapped_column(String(64), nullable=True)  # which model answered
    error: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
