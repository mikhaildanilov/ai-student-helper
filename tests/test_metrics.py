import io
import logging
import os
import subprocess
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from docx import Document as DocxDocument
from prometheus_client import REGISTRY
from sqlalchemy import select

from ai_student_helper.config import Settings
from ai_student_helper.corpus import dagster_entrypoint
from ai_student_helper.corpus.assets import run_corpus_build
from ai_student_helper.db.models import Answer, OutboxEvent
from ai_student_helper.logging import configure_logging, log_event
from ai_student_helper.metrics import record_rag_attempt
from ai_student_helper.queue.publisher import (
    OutboxEventMessage,
    OutboxPublisher,
)
from ai_student_helper.rag.pipeline import (
    AttemptContext,
    PipelinePermanentError,
    PipelineSuccess,
    PipelineTransientError,
)
from ai_student_helper.worker.app import WorkerService
from ai_student_helper.worker.lifecycle import LEASE_DURATION, claim_query
from tests.api_helpers import (
    BOT_HEADERS,
    mark_query_completed,
    private_key,
    private_payload,
    seed_corpus,
)
from tests.rag_helpers import FakeEmbeddingModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def metric_value(name: str, labels: dict[str, str] | None = None) -> float:
    value = REGISTRY.get_sample_value(name, labels)
    return 0.0 if value is None else float(value)


def write_docx(path: Path, title: str, paragraphs: list[str]) -> None:
    document = DocxDocument()
    document.add_paragraph(title)
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    path.parent.mkdir(parents=True, exist_ok=True)
    document.save(path)


def write_manifest(path: Path, entries: list[dict[str, Any]]) -> None:
    path.write_text(yaml.safe_dump(entries, allow_unicode=True), encoding="utf-8")


def make_settings(tmp_path: Path) -> Settings:
    documents_dir = tmp_path / "data" / "documents"
    documents_dir.mkdir(parents=True, exist_ok=True)
    sources_path = tmp_path / "data" / "sources.yaml"
    return Settings(
        _env_file=None,
        documents_dir=documents_dir,
        sources_path=sources_path,
        artifacts_dir=tmp_path / "artifacts",
        validation_cases_path=tmp_path / "validation_cases.yaml",
    )


def manifest_entry() -> dict[str, Any]:
    return {
        "document_key": "doc",
        "title": "Документ",
        "document_type": "regulation",
        "issuer": "Учебный отдел",
        "source_path": "doc/doc.docx",
        "official_url": "https://example.edu/document",
    }


async def create_ready_query(
    client,
    *,
    chat_id: int = 100,
    source_message_id: int = 1,
    text: str = "Можно ли перенести пересдачу?",
) -> uuid.UUID:
    created = await client.post(
        "/v1/queries",
        json=private_payload(
            user_id=chat_id,
            chat_id=chat_id,
            source_message_id=source_message_id,
            text=text,
        ),
        headers={
            **BOT_HEADERS,
            "Idempotency-Key": private_key(chat_id, source_message_id),
        },
    )
    assert created.status_code == 202
    query_id = uuid.UUID(created.json()["query_id"])
    ready = await client.post(
        f"/v1/queries/{query_id}/ready",
        json={"placeholder_message_id": 100 + source_message_id},
        headers=BOT_HEADERS,
    )
    assert ready.status_code == 200
    return query_id


class FakePipeline:
    def __init__(
        self,
        *,
        result: PipelineSuccess | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result or PipelineSuccess()
        self.error = error

    async def run(self, context: AttemptContext) -> PipelineSuccess:
        if self.error is not None:
            raise self.error
        return self.result


class FailingBroker:
    async def publish(self, event: OutboxEventMessage) -> None:
        raise RuntimeError("broker unavailable")


async def test_api_metrics_endpoint_tracks_accept_latency_and_hides_user_data(
    client,
    session_factory,
) -> None:
    await seed_corpus(session_factory)
    before = metric_value("api_accept_latency_seconds_count")
    text = "Уникальный вопрос 987654321"
    query_id = await create_ready_query(
        client,
        chat_id=555555,
        source_message_id=1,
        text=text,
    )
    assert query_id

    response = await client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "api_accept_latency_seconds" in response.text
    assert "outbox_pending" in response.text
    assert metric_value("api_accept_latency_seconds_count") >= before + 2
    assert text not in response.text
    assert "555555" not in response.text


async def test_worker_metrics_track_queue_wait_attempts_answers_and_stages(
    client,
    session_factory,
) -> None:
    await seed_corpus(session_factory)
    query_id = await create_ready_query(client)
    async with session_factory() as session:
        async with session.begin():
            event = await session.scalar(
                select(OutboxEvent).where(OutboxEvent.query_id == query_id)
            )
            assert event is not None
            event.published_at = datetime.now(UTC) - timedelta(seconds=2)
    stages = (
        "prepare",
        "embedding",
        "retrieval",
        "generation",
        "validation",
        "persist",
    )
    staged = {
        stage: metric_value("rag_latency_seconds_count", {"stage": stage}) for stage in stages
    }
    before_published_wait = metric_value(
        "queue_wait_seconds_count",
        {"stage": "published_to_started"},
    )
    before_created_wait = metric_value(
        "queue_wait_seconds_count",
        {"stage": "created_to_started"},
    )
    before_attempts = metric_value(
        "rag_attempts_total",
        {"result": "completed", "error_code": "none"},
    )
    before_answers = metric_value(
        "answers_total",
        {"outcome": "answered", "mode": "private"},
    )

    async def persist(session, query, attempt) -> None:
        session.add(
            Answer(
                id=uuid.uuid4(),
                query_id=query.id,
                outcome="answered",
                answer_text="Ответ",
                created_at=datetime.now(UTC),
            )
        )

    timing = {
        "prepare": 100.0,
        "embedding": 200.0,
        "retrieval": 300.0,
        "generation": 400.0,
        "validation": 500.0,
        "persist": 600.0,
    }
    pipeline = FakePipeline(result=PipelineSuccess(timings_ms=timing, persist=persist))
    service = WorkerService(session_factory, pipeline, worker_id="worker-metrics")

    result = await service.process_query(query_id)

    assert result == "completed"
    for stage in staged:
        assert metric_value("rag_latency_seconds_count", {"stage": stage}) == staged[stage] + 1
    assert (
        metric_value("queue_wait_seconds_count", {"stage": "published_to_started"})
        == before_published_wait + 1
    )
    assert (
        metric_value("queue_wait_seconds_count", {"stage": "created_to_started"})
        == before_created_wait + 1
    )
    assert (
        metric_value(
            "rag_attempts_total",
            {"result": "completed", "error_code": "none"},
        )
        == before_attempts + 1
    )
    assert (
        metric_value("answers_total", {"outcome": "answered", "mode": "private"})
        == before_answers + 1
    )


async def test_worker_records_failed_rag_attempt(
    client,
    session_factory,
) -> None:
    await seed_corpus(session_factory)
    query_id = await create_ready_query(
        client,
        chat_id=200,
        source_message_id=1,
    )
    before_failed = metric_value(
        "rag_attempts_total",
        {"result": "failed", "error_code": "INVALID_MODEL_OUTPUT"},
    )
    pipeline = FakePipeline(error=PipelinePermanentError("INVALID_MODEL_OUTPUT"))
    service = WorkerService(session_factory, pipeline, worker_id="worker-metrics")

    result = await service.process_query(query_id)

    assert result == "permanent_error"
    assert (
        metric_value(
            "rag_attempts_total",
            {"result": "failed", "error_code": "INVALID_MODEL_OUTPUT"},
        )
        == before_failed + 1
    )


async def test_worker_records_transient_error_metric(
    client,
    session_factory,
) -> None:
    await seed_corpus(session_factory)
    query_id = await create_ready_query(
        client,
        chat_id=201,
        source_message_id=1,
    )
    before_failed = metric_value(
        "rag_attempts_total",
        {"result": "failed", "error_code": "MODEL_ERROR"},
    )
    pipeline = FakePipeline(error=PipelineTransientError("MODEL_ERROR"))
    service = WorkerService(session_factory, pipeline, worker_id="worker-metrics")

    result = await service.process_query(query_id)

    assert result == "transient_error"
    assert (
        metric_value(
            "rag_attempts_total",
            {"result": "failed", "error_code": "MODEL_ERROR"},
        )
        == before_failed + 1
    )


async def test_claiming_expired_lease_records_failed_attempt(
    client,
    session_factory,
) -> None:
    await seed_corpus(session_factory)
    query_id = await create_ready_query(client)
    base = datetime.now(UTC)
    first = await claim_query(session_factory, query_id, "worker-1", now=base)
    assert first.context is not None
    before_expired = metric_value(
        "rag_attempts_total",
        {"result": "failed", "error_code": "LEASE_EXPIRED"},
    )

    second = await claim_query(
        session_factory,
        query_id,
        "worker-2",
        now=base + LEASE_DURATION + timedelta(seconds=1),
    )

    assert second.status.value == "claimed"
    assert (
        metric_value(
            "rag_attempts_total",
            {"result": "failed", "error_code": "LEASE_EXPIRED"},
        )
        == before_expired + 1
    )


def test_query_too_long_uses_bounded_error_label() -> None:
    before = metric_value(
        "rag_attempts_total",
        {"result": "failed", "error_code": "QUERY_TOO_LONG"},
    )

    record_rag_attempt("failed", "QUERY_TOO_LONG")

    assert (
        metric_value(
            "rag_attempts_total",
            {"result": "failed", "error_code": "QUERY_TOO_LONG"},
        )
        == before + 1
    )


def test_known_embedding_error_uses_bounded_error_label() -> None:
    before = metric_value(
        "rag_attempts_total",
        {"result": "failed", "error_code": "EMBEDDING_INVALID_OUTPUT"},
    )

    record_rag_attempt("failed", "EMBEDDING_INVALID_OUTPUT")

    assert (
        metric_value(
            "rag_attempts_total",
            {"result": "failed", "error_code": "EMBEDDING_INVALID_OUTPUT"},
        )
        == before + 1
    )


async def test_delivery_metrics_record_attempts_and_latencies(
    client,
    session_factory,
) -> None:
    await seed_corpus(session_factory)
    query_id = await create_ready_query(client)
    await mark_query_completed(session_factory, query_id)
    claim = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )
    item = claim.json()["deliveries"][0]
    before_delivered = metric_value(
        "delivery_attempts_total",
        {"result": "delivered", "error_code": "none"},
    )
    before_attempt_latency = metric_value("delivery_latency_seconds_count")
    before_end_to_end = metric_value("end_to_end_latency_seconds_count")

    report = await client.post(
        f"/v1/deliveries/{item['delivery_id']}/report",
        json={
            "lease_token": item["lease_token"],
            "status": "delivered",
            "telegram_message_id": 101,
        },
        headers=BOT_HEADERS,
    )

    assert report.status_code == 200
    assert (
        metric_value(
            "delivery_attempts_total",
            {"result": "delivered", "error_code": "none"},
        )
        == before_delivered + 1
    )
    assert metric_value("delivery_latency_seconds_count") == before_attempt_latency + 1
    assert metric_value("end_to_end_latency_seconds_count") == before_end_to_end + 1

    retry_query_id = await create_ready_query(
        client,
        chat_id=300,
        source_message_id=1,
    )
    await mark_query_completed(session_factory, retry_query_id)
    claim_retry = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )
    retry_item = claim_retry.json()["deliveries"][0]
    before_retry = metric_value(
        "delivery_attempts_total",
        {"result": "retry", "error_code": "TELEGRAM_UNAVAILABLE"},
    )
    retry = await client.post(
        f"/v1/deliveries/{retry_item['delivery_id']}/report",
        json={
            "lease_token": retry_item["lease_token"],
            "status": "retry",
            "error_code": "TELEGRAM_UNAVAILABLE",
        },
        headers=BOT_HEADERS,
    )
    assert retry.status_code == 200
    assert (
        metric_value(
            "delivery_attempts_total",
            {"result": "retry", "error_code": "TELEGRAM_UNAVAILABLE"},
        )
        == before_retry + 1
    )


async def test_publisher_refreshes_outbox_gauges(client, session_factory) -> None:
    await seed_corpus(session_factory)
    await create_ready_query(client)
    now = datetime.now(UTC) + timedelta(seconds=5)

    published = await OutboxPublisher(
        session_factory,
        FailingBroker(),
    ).process_once(now=now)

    assert published == 0
    assert metric_value("outbox_pending") == 1.0
    assert metric_value("outbox_oldest_age_seconds") > 0.0


async def test_corpus_build_updates_metrics(tmp_path: Path, session_factory) -> None:
    settings = make_settings(tmp_path)
    write_docx(
        settings.documents_dir / "doc" / "doc.docx",
        "Документ",
        ["1.1. Пересдачу можно перенести."],
    )
    write_manifest(settings.sources_path, [manifest_entry()])
    before_success = metric_value("corpus_last_success_timestamp")
    before_failures = metric_value("corpus_validation_failures_total")

    first = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(),
        validation_cases_path=tmp_path / "missing.yaml",
    )

    assert first.published is True
    assert metric_value("corpus_last_success_timestamp") > before_success

    write_docx(
        settings.documents_dir / "doc" / "doc.docx",
        "Документ",
        ["1.1. Пересдачу можно перенести.", "1.2. Новый пункт."],
    )
    settings.validation_cases_path.write_bytes(b"\xff\xfe\x00\x80")
    rejected = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(),
    )

    assert rejected.status == "failed"
    assert metric_value("corpus_validation_failures_total") == before_failures + 1


async def test_logs_and_metrics_do_not_include_user_data(
    client,
    session_factory,
) -> None:
    stream = io.StringIO()
    root = logging.getLogger()
    handlers = list(root.handlers)
    level = root.level
    configure_logging("api", stream=stream)
    try:
        await seed_corpus(session_factory)
        text = "Секретный вопрос 12345"
        created = await client.post(
            "/v1/queries",
            json=private_payload(
                user_id=777777,
                chat_id=777777,
                source_message_id=1,
                text=text,
            ),
            headers={
                **BOT_HEADERS,
                "Idempotency-Key": private_key(777777, 1),
            },
        )
        query_id = created.json()["query_id"]
        ready = await client.post(
            f"/v1/queries/{query_id}/ready",
            json={"placeholder_message_id": 101},
            headers=BOT_HEADERS,
        )
        assert ready.status_code == 200
        log_event(
            "test.user_data",
            query_id=query_id,
            text=text,
            telegram_user_id="777777",
        )
        metrics = await client.get("/metrics")
    finally:
        root.handlers.clear()
        root.handlers.extend(handlers)
        root.setLevel(level)
    logs = stream.getvalue()
    assert text not in logs
    assert "777777" not in logs
    assert text not in metrics.text
    assert "777777" not in metrics.text


def test_metrics_multiprocess_directory_is_created(tmp_path: Path) -> None:
    directory = tmp_path / "multiprocess"
    env = os.environ.copy()
    env["PROMETHEUS_MULTIPROC_DIR"] = str(directory)
    code = (
        "from ai_student_helper.metrics import metrics_payload, record_rag_attempt\n"
        "record_rag_attempt('completed')\n"
        "assert 'rag_attempts_total' in metrics_payload().decode('utf-8')\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert directory.is_dir()
    assert list(directory.glob("counter_*.db"))


def test_dagster_entrypoint_starts_metrics_server(monkeypatch) -> None:
    calls: list[Any] = []
    import dagster._daemon.cli as daemon_cli
    import dagster_webserver.cli as webserver_cli

    settings = Settings(
        _env_file=None,
        dagster_metrics_port=9201,
        metrics_host="127.0.0.1",
    )
    monkeypatch.setattr(dagster_entrypoint, "get_settings", lambda: settings)
    monkeypatch.setattr(
        dagster_entrypoint,
        "configure_logging",
        lambda service, level="INFO": calls.append(("logging", service)),
    )
    monkeypatch.setattr(
        dagster_entrypoint,
        "start_metrics_server",
        lambda port, host="0.0.0.0": calls.append(("metrics", port, host)),
    )
    monkeypatch.setattr(webserver_cli, "main", lambda: calls.append(("webserver",)))
    monkeypatch.setattr(daemon_cli, "main", lambda: calls.append(("daemon",)))
    monkeypatch.setattr(sys, "argv", ["entrypoint"])

    dagster_entrypoint.run_webserver_with_metrics()
    dagster_entrypoint.run_daemon_with_metrics()

    assert calls == [
        ("logging", "dagster-webserver"),
        ("metrics", 9201, "127.0.0.1"),
        ("webserver",),
        ("logging", "dagster-daemon"),
        ("metrics", 9201, "127.0.0.1"),
        ("daemon",),
    ]
