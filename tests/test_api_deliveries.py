import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from ai_student_helper.db.models import (
    Answer,
    Delivery,
    Dialog,
    Message,
    Query,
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


async def create_ready_private_query(client, *, placeholder: int = 101) -> uuid.UUID:
    created = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key()},
    )
    query_id = uuid.UUID(created.json()["query_id"])
    ready = await client.post(
        f"/v1/queries/{query_id}/ready",
        json={"placeholder_message_id": placeholder},
        headers=BOT_HEADERS,
    )
    assert ready.status_code == 200
    return query_id


async def create_ready_inline_query(
    client,
    *,
    inline_message_id: str = "inline-msg-1",
) -> uuid.UUID:
    created = await client.post(
        "/v1/queries",
        json=inline_payload(inline_message_id=inline_message_id),
        headers={
            **BOT_HEADERS,
            "Idempotency-Key": inline_key(inline_message_id),
        },
    )
    query_id = uuid.UUID(created.json()["query_id"])
    ready = await client.post(
        f"/v1/queries/{query_id}/ready",
        headers=BOT_HEADERS,
    )
    assert ready.status_code == 200
    return query_id


async def test_claim_completed_private_delivery(client, session_factory, corpus_id) -> None:
    query_id = await create_ready_private_query(client)
    await mark_query_completed(session_factory, query_id, text="Ответ студенту")

    response = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )

    assert response.status_code == 200
    deliveries = response.json()["deliveries"]
    assert len(deliveries) == 1
    item = deliveries[0]
    assert item["channel"] == "telegram_private"
    assert item["chat_id"] == 100
    assert item["placeholder_message_id"] == 101
    assert item["lease_token"]
    assert "inline_message_id" not in item
    result = item["result"]
    assert result["query_status"] == "completed"
    assert result["outcome"] == "answered"
    assert result["text"] == "Ответ студенту"
    assert len(result["citations"]) == 1
    assert result["citations"][0]["marker"] == 1
    assert result["citations"][0]["clause_ref"] == "п. 4.3"
    assert "diagnostics" not in result

    delivery = await get_delivery(session_factory, query_id)
    assert delivery is not None
    assert delivery.status == "claimed"
    assert delivery.attempt_count == 1
    assert delivery.lease_token == item["lease_token"]
    assert delivery.lease_until is not None
    assert delivery.lease_until > datetime.now(UTC)

    second_claim = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )
    assert second_claim.json() == {"deliveries": []}


async def test_claim_inline_delivery_returns_inline_address(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_inline_query(client)
    await mark_query_completed(session_factory, query_id)

    response = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 5},
        headers=BOT_HEADERS,
    )

    assert response.status_code == 200
    item = response.json()["deliveries"][0]
    assert item["channel"] == "telegram_inline"
    assert item["inline_message_id"] == "inline-msg-1"
    assert "chat_id" not in item
    assert "placeholder_message_id" not in item
    assert item["result"]["query_status"] == "completed"


async def test_claim_failed_query_returns_technical_failure(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_private_query(client)
    await mark_query_failed(session_factory, query_id, error_code="MODEL_ERROR")

    response = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )

    assert response.status_code == 200
    result = response.json()["deliveries"][0]["result"]
    assert result == {"query_status": "failed", "technical_failure": True}
    assert "error_code" not in result


async def test_claim_validation_and_permissions(client, corpus_id) -> None:
    unauthorized = await client.post("/v1/deliveries/claim", json={"limit": 10})
    assert unauthorized.status_code == 401

    operator = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=OPERATOR_HEADERS,
    )
    assert operator.status_code == 403

    too_many = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 21},
        headers=BOT_HEADERS,
    )
    assert too_many.status_code == 422
    assert too_many.json()["error_code"] == "validation_error"


async def test_claim_reclaims_expired_lease_and_stale_token_rejected(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_private_query(client)
    await mark_query_completed(session_factory, query_id)
    first_claim = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )
    first = first_claim.json()["deliveries"][0]

    async with session_factory() as session:
        async with session.begin():
            delivery = await session.scalar(select(Delivery).where(Delivery.query_id == query_id))
            assert delivery is not None
            delivery.lease_until = datetime.now(UTC) - timedelta(seconds=1)

    second_claim = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )
    assert second_claim.status_code == 200
    second = second_claim.json()["deliveries"][0]
    assert second["lease_token"] != first["lease_token"]

    delivery = await get_delivery(session_factory, query_id)
    assert delivery is not None
    assert delivery.attempt_count == 2
    assert delivery.status == "claimed"

    stale_report = await client.post(
        f"/v1/deliveries/{first['delivery_id']}/report",
        json={"lease_token": first["lease_token"], "status": "delivered"},
        headers=BOT_HEADERS,
    )
    assert stale_report.status_code == 409
    assert stale_report.json()["error_code"] == "stale_lease"

    delivery = await get_delivery(session_factory, query_id)
    assert delivery is not None
    assert delivery.status == "claimed"
    assert delivery.lease_token == second["lease_token"]

    fresh_report = await client.post(
        f"/v1/deliveries/{first['delivery_id']}/report",
        json={"lease_token": second["lease_token"], "status": "delivered"},
        headers=BOT_HEADERS,
    )
    assert fresh_report.status_code == 200
    assert fresh_report.json() == {"status": "delivered"}


async def test_claim_expired_exhausted_delivery_becomes_failed(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_private_query(client)
    await mark_query_completed(session_factory, query_id)
    first_claim = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )
    assert len(first_claim.json()["deliveries"]) == 1

    async with session_factory() as session:
        async with session.begin():
            delivery = await session.scalar(select(Delivery).where(Delivery.query_id == query_id))
            assert delivery is not None
            delivery.attempt_count = delivery.max_attempts
            delivery.lease_until = datetime.now(UTC) - timedelta(seconds=1)

    second_claim = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )

    assert second_claim.status_code == 200
    assert second_claim.json() == {"deliveries": []}
    delivery = await get_delivery(session_factory, query_id)
    assert delivery is not None
    assert delivery.status == "failed"
    assert delivery.last_error_code == "LEASE_EXPIRED"


async def test_delivery_retry_chain_stops_at_max_attempts(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_private_query(client)
    await mark_query_completed(session_factory, query_id)

    for attempt in range(5):
        claim = await client.post(
            "/v1/deliveries/claim",
            json={"limit": 10},
            headers=BOT_HEADERS,
        )
        assert claim.status_code == 200
        deliveries = claim.json()["deliveries"]
        assert len(deliveries) == 1
        item = deliveries[0]
        report = await client.post(
            f"/v1/deliveries/{item['delivery_id']}/report",
            json={
                "lease_token": item["lease_token"],
                "status": "retry",
                "error_code": "TELEGRAM_UNAVAILABLE",
            },
            headers=BOT_HEADERS,
        )
        assert report.status_code == 200
        expected_status = "ready" if attempt < 4 else "failed"
        assert report.json() == {"status": expected_status}
        async with session_factory() as session:
            async with session.begin():
                delivery = await session.scalar(
                    select(Delivery).where(Delivery.query_id == query_id)
                )
                assert delivery is not None
                assert delivery.attempt_count == attempt + 1
                if attempt < 4:
                    delivery.next_attempt_at = datetime.now(UTC) - timedelta(seconds=1)

    exhausted_claim = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )
    assert exhausted_claim.status_code == 200
    assert exhausted_claim.json() == {"deliveries": []}
    delivery = await get_delivery(session_factory, query_id)
    assert delivery is not None
    assert delivery.status == "failed"
    assert delivery.last_error_code == "MAX_ATTEMPTS_EXCEEDED"
    assert delivery.attempt_count == 5


async def test_ready_exhausted_delivery_is_failed_without_claim(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_private_query(client)
    await mark_query_completed(session_factory, query_id)
    async with session_factory() as session:
        async with session.begin():
            delivery = await session.scalar(
                select(Delivery).where(Delivery.query_id == query_id)
            )
            assert delivery is not None
            delivery.status = "ready"
            delivery.attempt_count = delivery.max_attempts
            delivery.next_attempt_at = datetime.now(UTC) - timedelta(seconds=1)

    response = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )

    assert response.status_code == 200
    assert response.json() == {"deliveries": []}
    delivery = await get_delivery(session_factory, query_id)
    assert delivery is not None
    assert delivery.status == "failed"
    assert delivery.last_error_code == "MAX_ATTEMPTS_EXCEEDED"


async def test_report_delivered_saves_assistant_message_once(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_private_query(client)
    await mark_query_completed(session_factory, query_id, text="Канонический ответ")
    claim = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )
    item = claim.json()["deliveries"][0]

    report = await client.post(
        f"/v1/deliveries/{item['delivery_id']}/report",
        json={
            "lease_token": item["lease_token"],
            "status": "delivered",
            "telegram_message_id": 555,
        },
        headers=BOT_HEADERS,
    )
    assert report.status_code == 200
    assert report.json() == {"status": "delivered"}

    async with session_factory() as session:
        query = await session.get(Query, query_id)
        assert query is not None
        dialog = await session.get(Dialog, query.dialog_id)
        assert dialog is not None
        assert dialog.last_seq_no == 2
        messages = (
            await session.scalars(
                select(Message).where(Message.dialog_id == dialog.id).order_by(Message.seq_no)
            )
        ).all()
        assert [(m.seq_no, m.role) for m in messages] == [(1, "user"), (2, "assistant")]
        assert messages[1].text == "Канонический ответ"
        assert messages[1].telegram_message_id == 555
        assert messages[1].query_id == query_id

    repeated = await client.post(
        f"/v1/deliveries/{item['delivery_id']}/report",
        json={
            "lease_token": item["lease_token"],
            "status": "delivered",
            "telegram_message_id": 555,
        },
        headers=BOT_HEADERS,
    )
    assert repeated.status_code == 200
    assert repeated.json() == {"status": "delivered"}
    async with session_factory() as session:
        messages = (
            await session.scalars(
                select(Message).where(Message.query_id == query_id, Message.role == "assistant")
            )
        ).all()
        assert len(messages) == 1
        dialog = await session.scalar(select(Dialog).where(Dialog.telegram_chat_id == 100))
        assert dialog is not None
        assert dialog.last_seq_no == 2


async def test_report_delivered_inline_creates_no_messages(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_inline_query(client)
    await mark_query_completed(session_factory, query_id)
    claim = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )
    item = claim.json()["deliveries"][0]

    report = await client.post(
        f"/v1/deliveries/{item['delivery_id']}/report",
        json={"lease_token": item["lease_token"], "status": "delivered"},
        headers=BOT_HEADERS,
    )

    assert report.status_code == 200
    async with session_factory() as session:
        messages = (await session.scalars(select(Message))).all()
        assert messages == []


async def test_report_delivered_failed_query_creates_no_assistant_message(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_private_query(client)
    await mark_query_failed(session_factory, query_id)
    claim = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )
    item = claim.json()["deliveries"][0]

    report = await client.post(
        f"/v1/deliveries/{item['delivery_id']}/report",
        json={"lease_token": item["lease_token"], "status": "delivered"},
        headers=BOT_HEADERS,
    )

    assert report.status_code == 200
    async with session_factory() as session:
        messages = (await session.scalars(select(Message))).all()
        assert len(messages) == 1
        assert messages[0].role == "user"
        query = await session.get(Query, query_id)
        assert query is not None
        assert query.status == "failed"
        assert query.error_code == "MODEL_ERROR"


async def test_report_retry_uses_delay_ladder(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_private_query(client)
    await mark_query_completed(session_factory, query_id)
    claim = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )
    item = claim.json()["deliveries"][0]
    expected_delays = [10, 60, 300]

    for index, expected_delay in enumerate(expected_delays):
        before = datetime.now(UTC)
        report = await client.post(
            f"/v1/deliveries/{item['delivery_id']}/report",
            json={
                "lease_token": item["lease_token"],
                "status": "retry",
                "error_code": "TELEGRAM_TIMEOUT",
            },
            headers=BOT_HEADERS,
        )
        assert report.status_code == 200
        assert report.json() == {"status": "ready"}
        delivery = await get_delivery(session_factory, query_id)
        assert delivery is not None
        assert delivery.status == "ready"
        assert delivery.last_error_code == "TELEGRAM_TIMEOUT"
        assert delivery.next_attempt_at is not None
        delta = (delivery.next_attempt_at - before).total_seconds()
        assert expected_delay - 2 <= delta <= expected_delay + 2
        query = await get_query(session_factory, query_id)
        assert query is not None
        assert query.status == "completed"
        async with session_factory() as session:
            assistant = (
                await session.scalars(select(Message).where(Message.role == "assistant"))
            ).all()
            assert assistant == []

        if index < len(expected_delays) - 1:
            async with session_factory() as session:
                async with session.begin():
                    delivery = await session.scalar(
                        select(Delivery).where(Delivery.query_id == query_id)
                    )
                    assert delivery is not None
                    delivery.next_attempt_at = datetime.now(UTC) - timedelta(seconds=1)
            next_claim = await client.post(
                "/v1/deliveries/claim",
                json={"limit": 10},
                headers=BOT_HEADERS,
            )
            item = next_claim.json()["deliveries"][0]
            assert item["delivery_id"] == claim.json()["deliveries"][0]["delivery_id"]


async def test_report_permanent_failure_keeps_answer_and_frees_dialog(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_private_query(client)
    await mark_query_completed(session_factory, query_id, text="Ответ сохранён")
    claim = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )
    item = claim.json()["deliveries"][0]

    report = await client.post(
        f"/v1/deliveries/{item['delivery_id']}/report",
        json={
            "lease_token": item["lease_token"],
            "status": "failed",
            "error_code": "MESSAGE_NOT_FOUND",
        },
        headers=BOT_HEADERS,
    )
    assert report.status_code == 200
    assert report.json() == {"status": "failed"}

    delivery = await get_delivery(session_factory, query_id)
    assert delivery is not None
    assert delivery.status == "failed"
    assert delivery.last_error_code == "MESSAGE_NOT_FOUND"
    query = await get_query(session_factory, query_id)
    assert query is not None
    assert query.status == "completed"
    async with session_factory() as session:
        answer = await session.scalar(select(Answer).where(Answer.query_id == query_id))
        assert answer is not None
        assert answer.answer_text == "Ответ сохранён"
        assistant = (
            await session.scalars(select(Message).where(Message.role == "assistant"))
        ).all()
        assert assistant == []

    repeated = await client.post(
        f"/v1/deliveries/{item['delivery_id']}/report",
        json={
            "lease_token": item["lease_token"],
            "status": "failed",
            "error_code": "MESSAGE_NOT_FOUND",
        },
        headers=BOT_HEADERS,
    )
    assert repeated.status_code == 200
    assert repeated.json() == {"status": "failed"}

    new_query = await client.post(
        "/v1/queries",
        json=private_payload(source_message_id=2, text="Новый вопрос"),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key(source_message_id=2)},
    )
    assert new_query.status_code == 202


async def test_report_wrong_token_is_stale_lease(client, session_factory, corpus_id) -> None:
    query_id = await create_ready_private_query(client)
    await mark_query_completed(session_factory, query_id)
    claim = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )
    item = claim.json()["deliveries"][0]

    response = await client.post(
        f"/v1/deliveries/{item['delivery_id']}/report",
        json={"lease_token": "wrong-token", "status": "delivered"},
        headers=BOT_HEADERS,
    )

    assert response.status_code == 409
    assert response.json()["error_code"] == "stale_lease"
    delivery = await get_delivery(session_factory, query_id)
    assert delivery is not None
    assert delivery.status == "claimed"
    assert delivery.attempt_count == 1


async def test_report_unknown_delivery_returns_not_found(client, corpus_id) -> None:
    response = await client.post(
        f"/v1/deliveries/{uuid.uuid4()}/report",
        json={"lease_token": "token", "status": "delivered"},
        headers=BOT_HEADERS,
    )
    assert response.status_code == 404
    assert response.json()["error_code"] == "delivery_not_found"
