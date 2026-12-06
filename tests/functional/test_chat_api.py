import asyncio
import uuid

from app.llm.base import ProviderError
from app.llm.fake_provider import FakeProvider
from app.models import MessageStatus
from tests.conftest import parse_sse

USER = {"X-User-Id": "alice"}
OUTAGE = ProviderError("overloaded", code="provider_unavailable", retryable=True)


async def new_conversation(client) -> str:
    resp = await client.post("/conversations", headers=USER)
    assert resp.status_code == 201
    return resp.json()["id"]


async def test_message_streams_reply_and_persists_both_sides(make_client):
    client, _ = await make_client()
    cid = await new_conversation(client)

    resp = await client.post(f"/conversations/{cid}/messages", json={"content": "hi bot"}, headers=USER)

    assert resp.status_code == 200
    events = parse_sse(resp.text)
    assert "".join(e[1]["text"] for e in events if e[0] == "delta") == "Echo: hi bot"
    assert events[-1][0] == "done"
    assert events[-1][1]["model"] == "fake"

    messages = (await client.get(f"/conversations/{cid}/messages", headers=USER)).json()
    assert [(m["role"], m["content"], m["status"]) for m in messages] == [
        ("user", "hi bot", "complete"),
        ("assistant", "Echo: hi bot", "complete"),
    ]


async def test_other_users_cannot_see_or_post_to_a_conversation(make_client):
    client, _ = await make_client()
    cid = await new_conversation(client)
    mallory = {"X-User-Id": "mallory"}
    assert (await client.get(f"/conversations/{cid}/messages", headers=mallory)).status_code == 404
    resp = await client.post(f"/conversations/{cid}/messages", json={"content": "x"}, headers=mallory)
    assert resp.status_code == 404


async def test_failover_is_invisible_to_the_client(make_client):
    client, _ = await make_client([FakeProvider("primary", fail_with=OUTAGE), FakeProvider("secondary")])
    cid = await new_conversation(client)
    resp = await client.post(f"/conversations/{cid}/messages", json={"content": "hi"}, headers=USER)
    events = parse_sse(resp.text)
    assert events[-1] == ("done", {"message_id": events[-1][1]["message_id"], "model": "secondary"})


async def test_provider_failure_becomes_error_event_and_is_recorded(make_client):
    client, _ = await make_client([FakeProvider("only", fail_with=OUTAGE, fail_after_chunks=1)])
    cid = await new_conversation(client)

    resp = await client.post(f"/conversations/{cid}/messages", json={"content": "hi"}, headers=USER)

    events = parse_sse(resp.text)
    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "provider_unavailable"
    assistant = (await client.get(f"/conversations/{cid}/messages", headers=USER)).json()[-1]
    assert assistant["status"] == MessageStatus.FAILED
    assert assistant["content"] == "Echo: "  # the partial text is kept for the record


async def test_failed_answers_are_not_fed_back_to_the_model(make_client):
    client, container = await make_client([FakeProvider("only", fail_with=OUTAGE, fail_after_chunks=1)])
    cid = await new_conversation(client)
    await client.post(f"/conversations/{cid}/messages", json={"content": "first"}, headers=USER)

    turn = await container.chat.prepare_turn(uuid.UUID(cid), "alice", "second", None)
    await container.redis.delete(f"lock:{turn.lock_key}")
    assert [(t.role, t.content) for t in turn.history] == [("user", "first"), ("user", "second")]


async def test_concurrent_messages_in_one_conversation_get_409(make_client):
    client, _ = await make_client([FakeProvider(delay_s=0.05)])
    cid = await new_conversation(client)

    async def send(text):
        return await client.post(f"/conversations/{cid}/messages", json={"content": text}, headers=USER)

    responses = await asyncio.gather(send("one"), send("two"))
    assert sorted(r.status_code for r in responses) == [200, 409]


async def test_lock_is_released_after_the_reply_so_the_next_message_works(make_client):
    client, _ = await make_client()
    cid = await new_conversation(client)
    for text in ("one", "two", "three"):
        resp = await client.post(f"/conversations/{cid}/messages", json={"content": text}, headers=USER)
        assert resp.status_code == 200


async def test_retried_request_with_same_idempotency_key_is_rejected(make_client):
    client, _ = await make_client()
    cid = await new_conversation(client)
    headers = {**USER, "Idempotency-Key": "req-123"}

    first = await client.post(f"/conversations/{cid}/messages", json={"content": "hi"}, headers=headers)
    retry = await client.post(f"/conversations/{cid}/messages", json={"content": "hi"}, headers=headers)

    assert first.status_code == 200
    assert retry.status_code == 409
    messages = (await client.get(f"/conversations/{cid}/messages", headers=USER)).json()
    assert sum(m["role"] == "user" for m in messages) == 1
    assert retry.json()["detail"]["message_id"] == messages[0]["id"]


async def test_rate_limit_returns_429_with_retry_after(make_client):
    client, _ = await make_client(rate_limit=2)
    cid = await new_conversation(client)
    statuses = []
    for _ in range(3):
        resp = await client.post(f"/conversations/{cid}/messages", json={"content": "x"}, headers=USER)
        statuses.append(resp.status_code)
    assert statuses == [200, 200, 429]
    assert resp.headers["Retry-After"] == "60"


async def test_client_disconnect_saves_partial_answer_and_releases_lock(make_client):
    _, container = await make_client([FakeProvider(reply="one two three four")])
    conversation = await container.chat.create_conversation("alice")
    turn = await container.chat.prepare_turn(conversation.id, "alice", "hi", None)

    stream = container.chat.stream_turn(turn)
    await anext(stream)  # the client receives one chunk...
    await stream.aclose()  # ...then disconnects

    messages = await container.chat.list_messages(conversation.id, "alice")
    assert (messages[-1].status, messages[-1].content) == (MessageStatus.INTERRUPTED, "one ")
    assert await container.redis.get(f"lock:{turn.lock_key}") is None


async def test_validation_rejects_empty_message(make_client):
    client, _ = await make_client()
    cid = await new_conversation(client)
    resp = await client.post(f"/conversations/{cid}/messages", json={"content": ""}, headers=USER)
    assert resp.status_code == 422


async def test_regenerate_after_failure_answers_without_duplicating_the_user_message(make_client):
    flaky = FakeProvider("only", fail_with=OUTAGE, fail_after_chunks=1)
    client, _ = await make_client([flaky])
    cid = await new_conversation(client)
    failed = await client.post(f"/conversations/{cid}/messages", json={"content": "hi"}, headers=USER)
    assert parse_sse(failed.text)[-1][0] == "error"

    flaky._fail_with = None  # the provider has recovered
    resp = await client.post(f"/conversations/{cid}/regenerate", headers=USER)

    assert resp.status_code == 200
    events = parse_sse(resp.text)
    assert events[-1][0] == "done"
    # the model saw the user message once, not the failed partial answer
    assert "".join(e[1]["text"] for e in events if e[0] == "delta") == "Echo: hi"
    messages = (await client.get(f"/conversations/{cid}/messages", headers=USER)).json()
    assert [(m["role"], m["status"]) for m in messages] == [
        ("user", "complete"),
        ("assistant", "failed"),  # kept for the record
        ("assistant", "complete"),
    ]


async def test_regenerate_after_a_crash_left_the_message_unanswered(make_client):
    _, container = await make_client()
    conversation = await container.chat.create_conversation("alice")
    turn = await container.chat.prepare_turn(conversation.id, "alice", "hello?", None)
    await container.redis.delete(f"lock:{turn.lock_key}")  # simulate a crash: no reply saved, lock expired

    regen = await container.chat.prepare_regenerate(conversation.id, "alice")
    events = [e async for e in container.chat.stream_turn(regen)]

    assert events[-1]["event"] == "done"
    assert regen.user_message_id == turn.user_message_id


async def test_regenerate_is_refused_when_the_latest_reply_completed(make_client):
    client, _ = await make_client()
    cid = await new_conversation(client)
    await client.post(f"/conversations/{cid}/messages", json={"content": "hi"}, headers=USER)

    resp = await client.post(f"/conversations/{cid}/regenerate", headers=USER)

    assert resp.status_code == 409
    assert "complete reply" in resp.json()["detail"]


async def test_regenerate_on_an_empty_conversation_is_refused(make_client):
    client, _ = await make_client()
    cid = await new_conversation(client)
    assert (await client.post(f"/conversations/{cid}/regenerate", headers=USER)).status_code == 409


async def test_regenerate_releases_the_lock_when_refused(make_client):
    client, _ = await make_client()
    cid = await new_conversation(client)
    await client.post(f"/conversations/{cid}/regenerate", headers=USER)  # 409: nothing to regenerate
    resp = await client.post(f"/conversations/{cid}/messages", json={"content": "hi"}, headers=USER)
    assert resp.status_code == 200  # the refused regenerate didn't leave the conversation locked


async def test_regenerate_on_someone_elses_conversation_is_404(make_client):
    client, _ = await make_client()
    cid = await new_conversation(client)
    resp = await client.post(f"/conversations/{cid}/regenerate", headers={"X-User-Id": "mallory"})
    assert resp.status_code == 404
