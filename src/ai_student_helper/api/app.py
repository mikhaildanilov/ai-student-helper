import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter

import uvicorn
from fastapi import FastAPI, Request, Response
from sqlalchemy import text

from ai_student_helper.api import admin, deliveries, queries
from ai_student_helper.api.errors import ApiError, register_error_handlers
from ai_student_helper.config import Settings, get_settings
from ai_student_helper.db.session import create_engine, create_session_factory
from ai_student_helper.logging import configure_logging, log_event
from ai_student_helper.metrics import (
    metrics_content_type,
    metrics_payload,
    observe_api_accept_latency,
)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Создать приложение FastAPI с маршрутами API и health-проверками."""

    app_settings = settings or get_settings()
    engine = create_engine(app_settings.database_url)
    session_factory = create_session_factory(engine)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        await engine.dispose()

    app = FastAPI(
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.settings = app_settings
    app.state.engine = engine
    app.state.session_factory = session_factory
    register_error_handlers(app)
    app.include_router(queries.router)
    app.include_router(deliveries.router)
    app.include_router(admin.router)

    @app.middleware("http")
    async def observe_accept_latency(request: Request, call_next):
        path = request.url.path
        is_accept_request = request.method == "POST" and (
            path == "/v1/queries" or (path.startswith("/v1/queries/") and path.endswith("/ready"))
        )
        started = perf_counter()
        try:
            return await call_next(request)
        finally:
            if is_accept_request:
                observe_api_accept_latency(perf_counter() - started)

    @app.get("/metrics")
    async def metrics_endpoint() -> Response:
        return Response(
            content=metrics_payload(),
            media_type=metrics_content_type(),
        )

    @app.get("/health/live")
    async def health_live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    async def health_ready() -> dict[str, str]:
        try:
            async with engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
        except Exception:
            log_event("health.not_ready", level=logging.ERROR, error_code="not_ready")
            raise ApiError(503, "not_ready", "Сервис не готов") from None
        return {"status": "ok"}

    return app


app = create_app()


def main() -> None:
    """Запустить API через uvicorn."""

    settings = get_settings()
    configure_logging("api", settings.log_level)
    uvicorn.run(
        "ai_student_helper.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        log_config=None,
    )
