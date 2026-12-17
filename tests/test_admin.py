import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from ai_student_helper.admin.streamlit_app import AdminApiClient, AdminApiClientError
from ai_student_helper.config import Settings
from ai_student_helper.db.models import (
    CorpusDocument,
    CorpusSnapshot,
)
from ai_student_helper.rag.pipeline import RagPipelineImpl
from ai_student_helper.worker.app import WorkerService
from tests.api_helpers import (
    BOT_HEADERS,
    OPERATOR_HEADERS,
    mark_query_failed,
)
from tests.rag_helpers import (
    ClauseSpec,
    FakeEmbeddingModel,
    FakeGigaChatClient,
    add_document,
    answer_json,
    create_ready_private_query,
    ensure_corpus_snapshot,
    interpretation_json,
)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
CHAT_ID = 123456789


async def run_completed_query(client, session_factory, corpus_id) -> uuid.UUID:
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[
            ClauseSpec(
                text="Пересдачу можно перенести при наличии справки.",
                clause_ref="п. 4.3",
            )
        ],
    )
    query_id = await create_ready_private_query(
        client,
        text="Можно ли перенести пересдачу?",
        chat_id=CHAT_ID,
        source_message_id=1,
    )
    settings = Settings(_env_file=None, prompts_dir=PROMPTS_DIR)
    pipeline = RagPipelineImpl(
        settings,
        session_factory,
        FakeGigaChatClient(
            chat_responses=[
                interpretation_json(search_query="перенос пересдачи"),
                answer_json(
                    claims=[
                        {
                            "text": "Пересдачу можно перенести при наличии справки.",
                            "citations": [
                                {
                                    "label": "C1",
                                    "quote": "Пересдачу можно перенести при наличии справки.",
                                }
                            ],
                        }
                    ]
                ),
            ]
        ),
        FakeEmbeddingModel(),
    )
    service = WorkerService(session_factory, pipeline, worker_id="worker-admin")
    assert await service.process_query(query_id) == "completed"
    claim = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )
    delivery = claim.json()["deliveries"][0]
    report = await client.post(
        f"/v1/deliveries/{delivery['delivery_id']}/report",
        json={
            "lease_token": delivery["lease_token"],
            "status": "delivered",
            "telegram_message_id": 101,
        },
        headers=BOT_HEADERS,
    )
    assert report.status_code == 200
    return query_id


@pytest.fixture
async def seeded_corpus(session_factory):
    return await ensure_corpus_snapshot(session_factory)


async def test_admin_auth_and_not_found(client, seeded_corpus) -> None:
    response = await client.get("/v1/admin/queries")
    assert response.status_code == 401
    response = await client.get("/v1/admin/queries", headers=BOT_HEADERS)
    assert response.status_code == 403
    response = await client.get("/v1/admin/corpora", headers=BOT_HEADERS)
    assert response.status_code == 403
    response = await client.get("/v1/admin/queries", headers=OPERATOR_HEADERS)
    assert response.status_code == 200
    response = await client.get(
        "/v1/admin/queries/corp/trace",
        headers=OPERATOR_HEADERS,
    )
    assert response.status_code == 422
    missing = await client.get(
        f"/v1/admin/queries/{uuid.uuid4()}/trace",
        headers=OPERATOR_HEADERS,
    )
    assert missing.status_code == 404
    assert missing.json()["error_code"] == "query_not_found"


async def test_admin_query_list_filters_and_masking(
    client,
    session_factory,
    seeded_corpus,
) -> None:
    completed_id = await run_completed_query(client, session_factory, seeded_corpus)
    failed_id = await create_ready_private_query(
        client,
        text="Второй вопрос",
        chat_id=987654321,
        source_message_id=1,
    )
    await mark_query_failed(session_factory, failed_id, error_code="MODEL_ERROR")

    response = await client.get("/v1/admin/queries", headers=OPERATOR_HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 2
    assert len(body["queries"]) == 2
    items = {item["query_id"]: item for item in body["queries"]}
    completed = items[str(completed_id)]
    assert completed["outcome"] == "answered"
    assert completed["status"] == "completed"
    assert completed["delivery_status"] == "delivered"
    assert completed["original_text"] is None
    assert completed["original_text_hidden"] is True
    assert completed["telegram_user_id"] == "12***89"
    assert "Можно ли перенести пересдачу?" not in response.text
    assert "123456789" not in response.text
    failed = items[str(failed_id)]
    assert failed["status"] == "failed"
    assert failed["error_code"] == "MODEL_ERROR"

    revealed = await client.get(
        "/v1/admin/queries",
        params={"reveal_personal_data": "true"},
        headers=OPERATOR_HEADERS,
    )
    revealed_items = {item["query_id"]: item for item in revealed.json()["queries"]}
    assert revealed_items[str(completed_id)]["original_text"] == "Можно ли перенести пересдачу?"
    assert revealed_items[str(completed_id)]["telegram_user_id"] == str(CHAT_ID)

    filtered = await client.get(
        "/v1/admin/queries",
        params={"status": "completed", "outcome": "answered", "mode": "private"},
        headers=OPERATOR_HEADERS,
    )
    assert filtered.json()["total"] == 1
    assert filtered.json()["queries"][0]["query_id"] == str(completed_id)

    by_corpus = await client.get(
        "/v1/admin/queries",
        params={"corpus_snapshot_id": str(seeded_corpus)},
        headers=OPERATOR_HEADERS,
    )
    assert by_corpus.json()["total"] == 2

    failed_only = await client.get(
        "/v1/admin/queries",
        params={"status": "failed"},
        headers=OPERATOR_HEADERS,
    )
    assert failed_only.json()["total"] == 1
    assert failed_only.json()["queries"][0]["query_id"] == str(failed_id)

    future = datetime.now(UTC) + timedelta(days=1)
    empty = await client.get(
        "/v1/admin/queries",
        params={"created_from": future.isoformat()},
        headers=OPERATOR_HEADERS,
    )
    assert empty.json()["total"] == 0

    paged = await client.get(
        "/v1/admin/queries",
        params={"limit": 1, "offset": 1},
        headers=OPERATOR_HEADERS,
    )
    assert paged.json()["total"] == 2
    assert len(paged.json()["queries"]) == 1


async def test_admin_query_trace_contains_search_answer_and_delivery(
    client,
    session_factory,
    seeded_corpus,
) -> None:
    query_id = await run_completed_query(client, session_factory, seeded_corpus)

    response = await client.get(
        f"/v1/admin/queries/{query_id}/trace",
        headers=OPERATOR_HEADERS,
    )

    assert response.status_code == 200
    trace = response.json()
    assert trace["query"]["query_id"] == str(query_id)
    assert trace["query"]["original_text"] is None
    assert trace["query"]["original_text_hidden"] is True
    assert trace["query"]["corpus_snapshot"] == "corpus-rag"
    assert trace["query"]["context_before_seq"] == 1
    assert trace["rag_config"]["generation_model_id"] == "GigaChat-2"
    assert len(trace["attempts"]) == 1
    assert trace["attempts"][0]["status"] == "completed"
    assert trace["attempts"][0]["timings_ms"]
    assert len(trace["retrieval_runs"]) == 1
    run = trace["retrieval_runs"][0]
    assert run["search_text"] == "перенос пересдачи"
    assert len(run["candidates"]) == 1
    candidate = run["candidates"][0]
    assert candidate["clause_ref"] == "п. 4.3"
    assert candidate["document_title"] == "Правила перевода"
    assert candidate["chunk_index"] == 0
    assert candidate["rank"] == 1
    assert candidate["clause_rank"] == 1
    assert candidate["distance"] == pytest.approx(0.0, abs=1e-6)
    assert candidate["included_in_prompt"] is True
    assert candidate["cited_in_answer"] is True
    assert candidate["reject_reason"] is None
    assert "справки" in candidate["text_fragment"]
    answer = trace["answer"]
    assert answer["outcome"] == "answered"
    assert answer["unsupported_parts"] == []
    assert answer["answer_text"] == "Пересдачу можно перенести при наличии справки."
    assert len(answer["claims"]) == 1
    assert len(answer["claims"][0]["citations"]) == 1
    citation = answer["claims"][0]["citations"][0]
    assert citation["quote"] == "Пересдачу можно перенести при наличии справки."
    assert citation["clause_ref"] == "п. 4.3"
    assert citation["document_title"] == "Правила перевода"
    assert citation["official_url"] == "https://example.edu/document"
    assert "page_from" not in citation
    assert "page_to" not in citation
    assert "anchor_url" not in citation
    assert "rephrased" not in run
    assert "original_search_text" not in run
    assert "search_token_count" not in run
    delivery = trace["delivery"]
    assert delivery["status"] == "delivered"
    assert delivery["channel"] == "telegram_private"
    assert delivery["attempt_count"] == 1
    assert "lease_token" not in response.text
    assert str(CHAT_ID) not in response.text

    revealed = await client.get(
        f"/v1/admin/queries/{query_id}/trace",
        params={"reveal_personal_data": "true"},
        headers=OPERATOR_HEADERS,
    )
    assert revealed.json()["query"]["original_text"] == "Можно ли перенести пересдачу?"
    assert revealed.json()["query"]["telegram_user_id"] == str(CHAT_ID)


async def test_admin_trace_for_failed_query(client, session_factory, seeded_corpus) -> None:
    query_id = await create_ready_private_query(
        client,
        text="Вопрос",
        chat_id=222222,
        source_message_id=1,
    )
    await mark_query_failed(session_factory, query_id, error_code="MODEL_ERROR")

    response = await client.get(
        f"/v1/admin/queries/{query_id}/trace",
        headers=OPERATOR_HEADERS,
    )

    assert response.status_code == 200
    trace = response.json()
    assert trace["query"]["status"] == "failed"
    assert trace["query"]["error_code"] == "MODEL_ERROR"
    assert trace["answer"] is None
    assert trace["retrieval_runs"] == []
    assert trace["delivery"]["status"] == "ready"


async def test_admin_corpora_lists_reports_and_active(
    client,
    session_factory,
    seeded_corpus,
) -> None:
    now = datetime.now(UTC)
    document_id = uuid.uuid4()
    async with session_factory() as session:
        async with session.begin():
            session.add(
                CorpusDocument(
                    id=document_id,
                    corpus_snapshot_id=seeded_corpus,
                    document_key="doc",
                    title="Документ",
                    document_type="regulation",
                    issuer="Учебный отдел",
                    source_location="doc.docx",
                    official_url="https://example.edu/document",
                    content_hash="hash",
                    artifact_uri="artifacts/hash.docx",
                    extraction_status="extracted",
                    created_at=now,
                )
            )
            session.add(
                CorpusSnapshot(
                    id=uuid.uuid4(),
                    snapshot_label="corpus-failed",
                    status="failed",
                    fingerprint="failed-fingerprint",
                    embedding_model_id="Qwen/Qwen3-Embedding-0.6B-int8-onnx",
                    embedding_artifact_sha256="sha",
                    chunker_version="v1",
                    chunk_target_tokens=320,
                    chunk_max_tokens=448,
                    chunk_overlap_tokens=48,
                    validation_report={
                        "errors": [{"code": "TEST", "message": "Ошибка"}],
                        "warnings": [],
                    },
                    created_at=now,
                )
            )

    response = await client.get("/v1/admin/corpora", headers=OPERATOR_HEADERS)

    assert response.status_code == 200
    body = response.json()
    assert body["active_corpus_snapshot_id"] == str(seeded_corpus)
    by_label = {item["snapshot_label"]: item for item in body["corpora"]}
    active = by_label["corpus-rag"]
    assert active["is_active"] is True
    assert active["fingerprint"] == "fingerprint-corpus-rag"
    assert active["documents"][0]["document_key"] == "doc"
    failed = by_label["corpus-failed"]
    assert failed["status"] == "failed"
    assert failed["is_active"] is False
    assert failed["validation_report"]["errors"][0]["code"] == "TEST"


def test_streamlit_admin_client_only_get() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/v1/admin/queries":
            return httpx.Response(200, json={"queries": [], "total": 0})
        if request.url.path.endswith("/trace"):
            return httpx.Response(200, json={"query": {"query_id": "q1"}})
        if request.url.path == "/v1/admin/corpora":
            return httpx.Response(200, json={"corpora": []})
        return httpx.Response(404, json={"error_code": "not_found", "message": "x"})

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport, base_url="http://test")
    api = AdminApiClient("http://test", "operator-token", client=http_client)

    api.list_queries(
        created_from=datetime(2026, 1, 1, tzinfo=UTC),
        created_to=datetime(2026, 1, 2, tzinfo=UTC),
        mode="private",
        status="completed",
        outcome="answered",
        limit=10,
        offset=5,
        reveal_personal_data=True,
    )
    api.get_query_trace("q1", reveal_personal_data=True)
    api.list_corpora()

    assert len(requests) == 3
    assert all(request.method == "GET" for request in requests)
    assert all(request.headers["authorization"] == "Bearer operator-token" for request in requests)
    assert requests[0].url.params["mode"] == "private"
    assert requests[0].url.params["reveal_personal_data"] == "true"
    assert requests[1].url.path == "/v1/admin/queries/q1/trace"
    assert requests[2].url.path == "/v1/admin/corpora"
    http_client.close()


def test_streamlit_admin_client_maps_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={"error_code": "forbidden", "message": "x"},
        )

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport, base_url="http://test")
    api = AdminApiClient("http://test", "bad-token", client=http_client)
    with pytest.raises(AdminApiClientError) as error:
        api.list_corpora()
    assert error.value.error_code == "forbidden"
    http_client.close()


def test_streamlit_app_has_no_write_http_methods() -> None:
    source = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "ai_student_helper"
        / "admin"
        / "streamlit_app.py"
    ).read_text(encoding="utf-8")
    for forbidden in (".post(", ".put(", ".patch(", ".delete("):
        assert forbidden not in source
    assert "httpx.Client" in source
