from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_student_helper.api.app import create_app
from ai_student_helper.api.errors import ApiError, register_error_handlers
from ai_student_helper.config import Settings
from tests.db_helpers import get_test_database_url


def make_client() -> TestClient:
    settings = Settings(
        _env_file=None,
        database_url=get_test_database_url(),
    )
    return TestClient(create_app(settings))


def test_health_live_responds() -> None:
    with make_client() as client:
        response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_ready_responds() -> None:
    with make_client() as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_ready_reports_unavailable_database() -> None:
    settings = Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://postgres:postgres@localhost:5432/missing_db",
    )
    with TestClient(create_app(settings)) as client:
        response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["error_code"] == "not_ready"


def test_not_found_uses_error_format() -> None:
    with make_client() as client:
        response = client.get("/missing")

    assert response.status_code == 404
    assert response.json() == {"error_code": "not_found", "message": "Ресурс не найден"}


def test_api_error_and_validation_use_error_format() -> None:
    app = FastAPI()
    register_error_handlers(app)

    @app.get("/boom")
    async def boom() -> None:
        raise ApiError(409, "dialog_busy", "Диалог занят")

    @app.get("/items")
    async def items(limit: int) -> dict[str, int]:
        return {"limit": limit}

    client = TestClient(app, raise_server_exceptions=False)

    boom_response = client.get("/boom")
    assert boom_response.status_code == 409
    assert boom_response.json() == {
        "error_code": "dialog_busy",
        "message": "Диалог занят",
    }

    validation_response = client.get("/items", params={"limit": "secret-value"})
    assert validation_response.status_code == 422
    assert validation_response.json() == {
        "error_code": "validation_error",
        "message": "Некорректный запрос",
    }
    assert "secret-value" not in validation_response.text
