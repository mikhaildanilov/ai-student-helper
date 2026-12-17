import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ai_student_helper.logging import log_event

ERROR_MESSAGES = {
    404: ("not_found", "Ресурс не найден"),
    405: ("method_not_allowed", "Метод не поддерживается"),
}


class ApiError(Exception):
    """Ошибка API в едином формате ответа."""

    def __init__(self, status_code: int, error_code: str, message: str) -> None:
        super().__init__(error_code)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message


def error_response(status_code: int, error_code: str, message: str) -> JSONResponse:
    """Собрать JSON-ответ об ошибке без пользовательских данных."""

    return JSONResponse(
        status_code=status_code,
        content={"error_code": error_code, "message": message},
    )


def register_error_handlers(app: FastAPI) -> None:
    """Зарегистрировать обработчики ошибок в едином формате."""

    @app.exception_handler(ApiError)
    async def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
        return error_response(exc.status_code, exc.error_code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return error_response(422, "validation_error", "Некорректный запрос")

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        error_code, message = ERROR_MESSAGES.get(
            exc.status_code,
            ("http_error", "Ошибка запроса"),
        )
        return error_response(exc.status_code, error_code, message)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        log_event("http.unexpected_error", level=logging.ERROR, error_code="internal_error")
        return error_response(500, "internal_error", "Внутренняя ошибка")
