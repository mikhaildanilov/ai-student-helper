import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import select

from ai_student_helper.db.models import (
    Delivery,
    Dialog,
    Message,
    OutboxEvent,
    Query,
    QueryStatus,
)
from tests.api_helpers import (
    BOT_HEADERS,
    OPERATOR_HEADERS,
    get_delivery,
    get_query,
    inline_key,
    inline_payload,
    mark_query_completed,
    mark_query_failed,
    private_key,
    private_payload,
    seed_corpus,
)


@pytest.fixture
async def corpus_id(session_factory):
    return await seed_corpus(session_factory)


async def count_rows(session_factory, model) -> int:
    async with session_factory() as session:
        rows = (await session.scalars(select(model))).all()
        return len(rows)


async def test_query_creation_requires_authentication(client, corpus_id) -> None:
    response = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={"Idempotency-Key": private_key()},
    )
    assert response.status_code == 401
    assert response.json()["error_code"] == "unauthorized"

    response = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={"Authorization": "Bearer wrong", "Idempotency-Key": private_key()},
    )
    assert response.status_code == 401

    response = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={**OPERATOR_HEADERS, "Idempotency-Key": private_key()},
    )
    assert response.status_code == 403
    assert response.json()["error_code"] == "forbidden"


async def test_create_private_query_preparing(client, session_factory, corpus_id) -> None:
    response = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key()},
    )

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "preparing"
    assert body["corpus_version"] == "corpus-2026-12-15.1"
    assert body["rag_config_id"] == "8d8e0f0d-1d7c-4a0f-9d1a-4a0e3d1c2b11"
    query_id = uuid.UUID(body["query_id"])

    async with session_factory() as session:
        query = await session.get(Query, query_id)
        assert query is not None
        assert query.status == "preparing"
        assert query.corpus_version_id == corpus_id
        assert query.original_text == "Можно ли перенести пересдачу?"
        assert query.as_of_date == datetime.now(UTC).date()
        dialog = await session.scalar(select(Dialog).where(Dialog.telegram_chat_id == 100))
        assert dialog is not None
        assert query.dialog_id == dialog.id

    assert await count_rows(session_factory, Message) == 0
    assert await count_rows(session_factory, Delivery) == 0
    assert await count_rows(session_factory, OutboxEvent) == 0


async def test_idempotent_repeat_returns_same_query(client, session_factory, corpus_id) -> None:
    headers = {**BOT_HEADERS, "Idempotency-Key": private_key()}
    first = await client.post("/v1/queries", json=private_payload(), headers=headers)
    second = await client.post("/v1/queries", json=private_payload(), headers=headers)

    assert first.status_code == 202
    assert second.status_code == 200
    assert second.json()["query_id"] == first.json()["query_id"]
    assert second.json()["status"] == "preparing"
    assert await count_rows(session_factory, Query) == 1
    assert await count_rows(session_factory, Dialog) == 1


async def test_idempotency_conflict_on_different_body(client, session_factory, corpus_id) -> None:
    headers = {**BOT_HEADERS, "Idempotency-Key": private_key()}
    first = await client.post("/v1/queries", json=private_payload(), headers=headers)
    second = await client.post(
        "/v1/queries",
        json=private_payload(text="Другой вопрос"),
        headers=headers,
    )

    assert second.status_code == 409
    assert second.json()["error_code"] == "idempotency_conflict"
    async with session_factory() as session:
        query = await session.get(Query, uuid.UUID(first.json()["query_id"]))
        assert query is not None
        assert query.original_text == "Можно ли перенести пересдачу?"
    assert await count_rows(session_factory, Query) == 1


async def test_dialog_busy_blocks_second_private_query(client, session_factory, corpus_id) -> None:
    first = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key()},
    )
    assert first.status_code == 202

    second = await client.post(
        "/v1/queries",
        json=private_payload(source_message_id=2, text="Второй вопрос"),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key(source_message_id=2)},
    )

    assert second.status_code == 409
    assert second.json()["error_code"] == "dialog_busy"
    assert await count_rows(session_factory, Query) == 1


async def test_new_query_allowed_after_delivery_finished(
    client,
    session_factory,
    corpus_id,
) -> None:
    first = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key()},
    )
    query_id = uuid.UUID(first.json()["query_id"])
    ready = await client.post(
        f"/v1/queries/{query_id}/ready",
        json={"placeholder_message_id": 101},
        headers=BOT_HEADERS,
    )
    assert ready.status_code == 200
    await mark_query_completed(session_factory, query_id)
    claim = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )
    delivery = claim.json()["deliveries"][0]
    report = await client.post(
        f"/v1/deliveries/{delivery['delivery_id']}/report",
        json={"lease_token": delivery["lease_token"], "status": "delivered"},
        headers=BOT_HEADERS,
    )
    assert report.status_code == 200

    second = await client.post(
        "/v1/queries",
        json=private_payload(source_message_id=2, text="Второй вопрос"),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key(source_message_id=2)},
    )
    assert second.status_code == 202
    assert await count_rows(session_factory, Query) == 2


async def test_prepare_timeout_frees_private_dialog(
    client,
    session_factory,
    corpus_id,
) -> None:
    first = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key()},
    )
    assert first.status_code == 202
    first_query_id = uuid.UUID(first.json()["query_id"])
    first_query = await get_query(session_factory, first_query_id)
    assert first_query is not None
    dialog_id = first_query.dialog_id

    async with session_factory() as session:
        async with session.begin():
            query = await session.get(Query, first_query_id)
            assert query is not None
            query.status = QueryStatus.FAILED.value
            query.error_code = "PREPARE_TIMEOUT"
            query.finished_at = datetime.now(UTC)

    delivery = await get_delivery(session_factory, first_query_id)
    assert delivery is None

    second = await client.post(
        "/v1/queries",
        json=private_payload(source_message_id=2, text="Второй вопрос"),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key(source_message_id=2)},
    )

    assert second.status_code == 202
    assert second.json()["status"] == "preparing"
    second_query = await get_query(session_factory, uuid.UUID(second.json()["query_id"]))
    assert second_query is not None
    assert second_query.dialog_id == dialog_id
    assert await count_rows(session_factory, Query) == 2


async def test_configuration_mismatch_returns_503(client, session_factory) -> None:
    await seed_corpus(session_factory, embedding_model_id="OtherEmbeddings")

    response = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key()},
    )

    assert response.status_code == 503
    assert response.json()["error_code"] == "configuration_mismatch"
    assert await count_rows(session_factory, Query) == 0


async def test_configuration_artifact_mismatch_returns_503(
    client,
    session_factory,
) -> None:
    await seed_corpus(session_factory, embedding_artifact_sha256="other-sha")

    response = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key()},
    )

    assert response.status_code == 503
    assert response.json()["error_code"] == "configuration_mismatch"
    assert await count_rows(session_factory, Query) == 0


async def test_ready_private_creates_history_delivery_and_outbox(
    client,
    session_factory,
    corpus_id,
) -> None:
    created = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key()},
    )
    query_id = uuid.UUID(created.json()["query_id"])

    ready = await client.post(
        f"/v1/queries/{query_id}/ready",
        json={"placeholder_message_id": 101},
        headers=BOT_HEADERS,
    )

    assert ready.status_code == 200
    assert ready.json() == {"status": "accepted"}
    async with session_factory() as session:
        query = await session.get(Query, query_id)
        assert query is not None
        assert query.status == "accepted"
        assert query.context_before_seq == 1
        assert query.user_message_id is not None
        dialog = await session.get(Dialog, query.dialog_id)
        assert dialog is not None
        assert dialog.last_seq_no == 1
        message = await session.get(Message, query.user_message_id)
        assert message is not None
        assert message.role == "user"
        assert message.seq_no == 1
        assert message.text == "Можно ли перенести пересдачу?"
        delivery = await session.scalar(select(Delivery).where(Delivery.query_id == query_id))
        assert delivery is not None
        assert delivery.channel == "telegram_private"
        assert delivery.chat_id == 100
        assert delivery.placeholder_message_id == 101
        assert delivery.status == "pending"
        outbox = await session.scalar(select(OutboxEvent).where(OutboxEvent.query_id == query_id))
        assert outbox is not None
        assert outbox.event_type == "rag.query.requested"

    repeated = await client.post(
        f"/v1/queries/{query_id}/ready",
        json={"placeholder_message_id": 101},
        headers=BOT_HEADERS,
    )
    assert repeated.status_code == 200
    assert repeated.json() == {"status": "accepted"}
    assert await count_rows(session_factory, Message) == 1
    assert await count_rows(session_factory, Delivery) == 1
    assert await count_rows(session_factory, OutboxEvent) == 1

    conflict = await client.post(
        f"/v1/queries/{query_id}/ready",
        json={"placeholder_message_id": 102},
        headers=BOT_HEADERS,
    )
    assert conflict.status_code == 409
    assert conflict.json()["error_code"] == "address_conflict"


async def test_ready_private_requires_placeholder(client, corpus_id) -> None:
    created = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key()},
    )
    query_id = created.json()["query_id"]

    response = await client.post(
        f"/v1/queries/{query_id}/ready",
        headers=BOT_HEADERS,
    )

    assert response.status_code == 422
    assert response.json()["error_code"] == "validation_error"


async def test_inline_query_skips_dialog_and_history(client, session_factory, corpus_id) -> None:
    created = await client.post(
        "/v1/queries",
        json=inline_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": inline_key()},
    )
    assert created.status_code == 202
    query_id = uuid.UUID(created.json()["query_id"])

    async with session_factory() as session:
        query = await session.get(Query, query_id)
        assert query is not None
        assert query.mode == "inline"
        assert query.dialog_id is None
        assert query.user_message_id is None
        assert query.context_before_seq is None

    address_conflict = await client.post(
        f"/v1/queries/{query_id}/ready",
        json={"placeholder_message_id": 101},
        headers=BOT_HEADERS,
    )
    assert address_conflict.status_code == 409
    assert address_conflict.json()["error_code"] == "address_conflict"
    assert await count_rows(session_factory, Delivery) == 0
    assert await count_rows(session_factory, OutboxEvent) == 0

    ready = await client.post(
        f"/v1/queries/{query_id}/ready",
        headers=BOT_HEADERS,
    )
    assert ready.status_code == 200
    assert ready.json() == {"status": "accepted"}

    async with session_factory() as session:
        delivery = await session.scalar(select(Delivery).where(Delivery.query_id == query_id))
        assert delivery is not None
        assert delivery.channel == "telegram_inline"
        assert delivery.inline_message_id == "inline-msg-1"
        assert delivery.chat_id is None
        assert delivery.placeholder_message_id is None
        query = await session.get(Query, query_id)
        assert query is not None
        assert query.user_message_id is None
        assert query.context_before_seq is None
    assert await count_rows(session_factory, Message) == 0
    assert await count_rows(session_factory, Dialog) == 0

    repeated = await client.post(
        f"/v1/queries/{query_id}/ready",
        headers=BOT_HEADERS,
    )
    assert repeated.status_code == 200
    assert repeated.json() == {"status": "accepted"}
    assert await count_rows(session_factory, Delivery) == 1
    assert await count_rows(session_factory, OutboxEvent) == 1

    conflict = await client.post(
        f"/v1/queries/{query_id}/ready",
        json={"placeholder_message_id": 101},
        headers=BOT_HEADERS,
    )
    assert conflict.status_code == 409
    assert conflict.json()["error_code"] == "address_conflict"


async def test_inline_query_requires_matching_idempotency_key(
    client,
    session_factory,
    corpus_id,
) -> None:
    response = await client.post(
        "/v1/queries",
        json=inline_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": "telegram:inline:other"},
    )

    assert response.status_code == 422
    assert response.json()["error_code"] == "validation_error"
    assert await count_rows(session_factory, Query) == 0


async def test_ready_non_preparing_without_delivery_is_invalid_state(
    client,
    session_factory,
    corpus_id,
) -> None:
    created = await client.post(
        "/v1/queries",
        json=inline_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": inline_key()},
    )
    query_id = uuid.UUID(created.json()["query_id"])
    async with session_factory() as session:
        async with session.begin():
            query = await session.get(Query, query_id)
            assert query is not None
            query.status = QueryStatus.FAILED.value
            query.error_code = "PREPARE_TIMEOUT"
            query.finished_at = datetime.now(UTC)

    response = await client.post(
        f"/v1/queries/{query_id}/ready",
        headers=BOT_HEADERS,
    )

    assert response.status_code == 409
    assert response.json()["error_code"] == "invalid_state"


async def test_get_query_public_status(client, session_factory, corpus_id) -> None:
    created = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key()},
    )
    query_id = created.json()["query_id"]

    response = await client.get(f"/v1/queries/{query_id}", headers=OPERATOR_HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["query_id"] == query_id
    assert body["mode"] == "private"
    assert body["status"] == "preparing"
    assert body["corpus_version"] == "corpus-2026-12-15.1"
    assert body["finished_at"] is None
    assert "outcome" not in body
    assert "text" not in body
    assert "citations" not in body
    assert "request_hash" not in body
    assert "idempotency_key" not in body


async def test_get_completed_query_returns_public_citations(
    client,
    session_factory,
    corpus_id,
) -> None:
    created = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key()},
    )
    query_id = uuid.UUID(created.json()["query_id"])
    await client.post(
        f"/v1/queries/{query_id}/ready",
        json={"placeholder_message_id": 101},
        headers=BOT_HEADERS,
    )
    await mark_query_completed(
        session_factory,
        query_id,
        text="Можно перенести при наличии справки.",
        reason_code=None,
    )

    response = await client.get(f"/v1/queries/{query_id}", headers=BOT_HEADERS)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["outcome"] == "answered"
    assert body["text"] == "Можно перенести при наличии справки."
    assert body["reason_code"] is None
    assert len(body["citations"]) == 1
    citation = body["citations"][0]
    assert citation["marker"] == 1
    assert citation["claim_position"] == 0
    assert citation["document_title"] == "Правила перевода"
    assert citation["revision_label"] == "ред. от 01.09.2026"
    assert citation["clause_ref"] == "п. 4.3"
    assert citation["page_from"] is None
    assert citation["quote"] == "Текст положения"
    assert citation["official_url"] == "https://example.edu/document"
    assert citation["anchor_url"] is None
    assert "diagnostics" not in body


async def test_get_failed_query_returns_error_code(client, session_factory, corpus_id) -> None:
    created = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key()},
    )
    query_id = uuid.UUID(created.json()["query_id"])
    await client.post(
        f"/v1/queries/{query_id}/ready",
        json={"placeholder_message_id": 101},
        headers=BOT_HEADERS,
    )
    await mark_query_failed(session_factory, query_id, error_code="INVALID_MODEL_OUTPUT")

    response = await client.get(f"/v1/queries/{query_id}", headers=OPERATOR_HEADERS)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "failed"
    assert body["error_code"] == "INVALID_MODEL_OUTPUT"
    assert "outcome" not in body
    assert "text" not in body
    assert "citations" not in body
