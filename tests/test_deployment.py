import json
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COMPOSE_PATH = PROJECT_ROOT / "docker-compose.yml"


def load_compose() -> dict[str, Any]:
    return yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))


def service_environment(service: dict[str, Any]) -> dict[str, Any]:
    return service.get("environment") or {}


def test_compose_contains_required_services_and_infrastructure() -> None:
    compose = load_compose()
    services = compose["services"]

    assert {
        "bot",
        "api",
        "outbox-publisher",
        "rag-worker",
        "postgres",
        "rabbitmq",
        "dagster-daemon",
        "dagster-webserver",
        "streamlit",
        "prometheus",
        "grafana",
        "migrate",
    } <= set(services)
    assert services["postgres"]["image"] == "pgvector/pgvector:1.0.0-pg19"
    assert "postgres_data:/var/lib/postgresql" in services["postgres"]["volumes"]
    assert services["rabbitmq"]["image"] == "rabbitmq:4.4.2-management"
    assert services["prometheus"]["image"] == "prom/prometheus:v3.17.0"
    assert services["grafana"]["image"] == "grafana/grafana:13.3.3"
    assert services["migrate"]["restart"] == "no"
    assert "postgres_data" in compose["volumes"]
    assert "rabbitmq_data" in compose["volumes"]
    assert "artifacts" in compose["volumes"]
    assert "dagster_home" in compose["volumes"]


def test_compose_migrate_job_runs_migrations_roles_and_sync() -> None:
    compose = load_compose()
    migrate = compose["services"]["migrate"]
    command = " ".join(migrate["command"])

    assert "ai_student_helper.db.bootstrap" in command
    bootstrap_source = (
        PROJECT_ROOT / "src" / "ai_student_helper" / "db" / "bootstrap.py"
    ).read_text(encoding="utf-8")
    assert "command.upgrade" in bootstrap_source
    assert "configure_roles" in bootstrap_source
    assert "sync_sources" not in bootstrap_source
    assert migrate["depends_on"]["postgres"]["condition"] == "service_healthy"
    assert "POSTGRES_PASSWORD" in migrate["environment"]["DATABASE_URL"]


def test_compose_bind_mounts_and_model_isolation() -> None:
    services = load_compose()["services"]
    model_mount = (
        "./models/qwen3-embedding-0.6b-int8-onnx:/app/models/qwen3-embedding-0.6b-int8-onnx:ro"
    )
    for name in ("rag-worker", "dagster-daemon", "dagster-webserver"):
        assert model_mount in services[name]["volumes"]
    for name in ("api", "bot", "outbox-publisher", "streamlit", "migrate"):
        volumes = services[name].get("volumes") or []
        assert all("qwen3-embedding" not in mount for mount in volumes)
    for name in ("dagster-daemon", "dagster-webserver"):
        assert "./data:/app/data:ro" in services[name]["volumes"]
        assert "./data/documents:/app/data/documents:ro" not in services[name]["volumes"]
        assert "./data/sources.yaml:/app/data/sources.yaml:ro" not in services[name]["volumes"]
        assert "artifacts:/app/artifacts" in services[name]["volumes"]
    assert not services["migrate"].get("volumes")


def test_compose_environment_isolation() -> None:
    services = load_compose()["services"]
    for name in (
        "postgres",
        "rabbitmq",
        "migrate",
        "api",
        "bot",
        "outbox-publisher",
        "dagster-daemon",
        "dagster-webserver",
        "streamlit",
        "prometheus",
        "grafana",
    ):
        keys = service_environment(services[name])
        assert not [key for key in keys if key.startswith("GIGACHAT_")], name
    worker_env = service_environment(services["rag-worker"])
    assert any(key.startswith("GIGACHAT_") for key in worker_env)
    assert any(key.startswith("EMBEDDING_") for key in worker_env)
    for name in ("dagster-daemon", "dagster-webserver"):
        dagster_env = service_environment(services[name])
        assert any(key.startswith("EMBEDDING_") for key in dagster_env)
        assert not [key for key in dagster_env if key.startswith("GIGACHAT_")]

    bot_env = service_environment(services["bot"])
    assert "DATABASE_URL" not in bot_env
    assert not [key for key in bot_env if key.startswith("RABBITMQ")]
    assert not [key for key in bot_env if key.startswith("GIGACHAT")]
    assert "TELEGRAM_PROXY_URL" in bot_env
    assert "host.docker.internal:host-gateway" in services["bot"]["extra_hosts"]
    api_env = service_environment(services["api"])
    assert not [key for key in api_env if key.startswith("GIGACHAT")]
    assert "TELEGRAM_BOT_TOKEN" not in api_env
    assert not [key for key in api_env if key.startswith("RABBITMQ")]
    publisher_env = service_environment(services["outbox-publisher"])
    assert not [key for key in publisher_env if key.startswith("GIGACHAT")]
    assert "TELEGRAM_BOT_TOKEN" not in publisher_env
    streamlit_env = service_environment(services["streamlit"])
    assert "DATABASE_URL" not in streamlit_env
    assert not [key for key in streamlit_env if key.startswith("GIGACHAT")]


def test_compose_healthchecks_and_startup_order() -> None:
    services = load_compose()["services"]
    for name in (
        "postgres",
        "rabbitmq",
        "api",
        "outbox-publisher",
        "rag-worker",
        "dagster-daemon",
        "dagster-webserver",
        "streamlit",
        "prometheus",
        "grafana",
    ):
        assert "healthcheck" in services[name], name
    api_depends = services["api"]["depends_on"]
    assert api_depends["postgres"]["condition"] == "service_healthy"
    assert api_depends["migrate"]["condition"] == "service_completed_successfully"
    assert services["bot"]["depends_on"]["api"]["condition"] == "service_healthy"
    assert services["outbox-publisher"]["depends_on"]["rabbitmq"]["condition"] == "service_healthy"
    assert (
        services["rag-worker"]["depends_on"]["migrate"]["condition"]
        == "service_completed_successfully"
    )
    assert (
        services["dagster-daemon"]["depends_on"]["migrate"]["condition"]
        == "service_completed_successfully"
    )
    assert (
        services["dagster-daemon"]["depends_on"]["dagster-webserver"]["condition"]
        == "service_healthy"
    )
    assert (
        services["dagster-webserver"]["depends_on"]["migrate"]["condition"]
        == "service_completed_successfully"
    )
    for name in ("dagster-daemon", "dagster-webserver"):
        command = services[name]["command"]
        assert "-m" in command
        assert command[command.index("-m") + 1] == "ai_student_helper.corpus.definitions"


def test_compose_exposes_only_localhost_operator_interfaces() -> None:
    services = load_compose()["services"]
    published: dict[str, list[str]] = {}
    for name, service in services.items():
        ports = service.get("ports") or []
        if ports:
            published[name] = ports
        for port in ports:
            assert str(port).startswith("127.0.0.1:"), (name, port)

    assert set(published) == {
        "rabbitmq",
        "dagster-webserver",
        "streamlit",
        "grafana",
    }
    assert "3000:3000" in published["dagster-webserver"][0]
    assert "8501:8501" in published["streamlit"][0]
    assert "3001:3000" in published["grafana"][0]
    assert "15672:15672" in published["rabbitmq"][0]


def test_dockerfile_and_monitoring_assets() -> None:
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12.3-slim-bookworm" in dockerfile
    assert "ghcr.io" not in dockerfile
    assert "uv==0.13.16" in dockerfile
    assert "COPY prompts ./prompts" in dockerfile
    assert "COPY src ./src" in dockerfile
    assert "COPY docker/dagster/dagster.yaml" in dockerfile
    assert "COPY docker/certs/russian_trusted_root_ca.cer" in dockerfile
    assert "USER app" in dockerfile
    assert ".env" not in dockerfile

    prometheus = yaml.safe_load(
        (PROJECT_ROOT / "docker" / "prometheus" / "prometheus.yml").read_text(encoding="utf-8")
    )
    targets = {
        target
        for job in prometheus["scrape_configs"]
        for static_config in job["static_configs"]
        for target in static_config["targets"]
    }
    assert targets == {
        "api:8000",
        "outbox-publisher:9100",
        "rag-worker:9100",
        "dagster-webserver:9100",
        "dagster-daemon:9100",
    }
    dashboard = json.loads(
        (PROJECT_ROOT / "docker" / "grafana" / "dashboards" / "ai-student-helper.json").read_text(
            encoding="utf-8"
        )
    )
    panel_titles = " ".join(panel["title"] for panel in dashboard["panels"])
    assert "API accept latency" in panel_titles
    assert "Outbox" in panel_titles
    assert "Corpus" in panel_titles

    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    for key in (
        "POSTGRES_PASSWORD=",
        "RABBITMQ_PASSWORD=",
        "API_DB_PASSWORD=",
        "PUBLISHER_DB_PASSWORD=",
        "WORKER_DB_PASSWORD=",
        "DAGSTER_DB_PASSWORD=",
        "GRAFANA_DB_PASSWORD=",
        "GRAFANA_ADMIN_PASSWORD=",
        "TELEGRAM_PROXY_URL=",
    ):
        assert key in env_example
