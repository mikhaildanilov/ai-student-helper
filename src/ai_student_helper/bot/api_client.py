from dataclasses import dataclass
from typing import Any

import httpx


class ApiTransportError(Exception):
    """Сетевая ошибка или тайм-аут при обращении к внутреннему API."""


@dataclass(frozen=True)
class ApiResponse:
    status_code: int
    data: dict[str, Any]


class BotApiClient:
    """HTTP-клиент внутреннего FastAPI для Telegram-бота."""

    def __init__(
        self,
        base_url: str,
        bot_token: str,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = 15.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._bot_token = bot_token
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=timeout,
        )

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> ApiResponse:
        request_headers = {"Authorization": f"Bearer {self._bot_token}"}
        if headers:
            request_headers.update(headers)
        try:
            response = await self._client.request(
                method,
                f"{self._base_url}{path}",
                json=json_body,
                headers=request_headers,
            )
        except httpx.HTTPError as exc:
            raise ApiTransportError(str(exc)) from exc
        try:
            data = response.json()
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        return ApiResponse(status_code=response.status_code, data=data)

    async def create_query(
        self,
        payload: dict[str, Any],
        idempotency_key: str,
    ) -> ApiResponse:
        return await self._request(
            "POST",
            "/v1/queries",
            json_body=payload,
            headers={"Idempotency-Key": idempotency_key},
        )

    async def ready_query(
        self,
        query_id: str,
        placeholder_message_id: int | None = None,
    ) -> ApiResponse:
        body = (
            {"placeholder_message_id": placeholder_message_id}
            if placeholder_message_id is not None
            else {}
        )
        return await self._request(
            "POST",
            f"/v1/queries/{query_id}/ready",
            json_body=body,
        )

    async def get_query(self, query_id: str) -> ApiResponse:
        return await self._request("GET", f"/v1/queries/{query_id}")

    async def claim_deliveries(self, limit: int = 10) -> ApiResponse:
        return await self._request(
            "POST",
            "/v1/deliveries/claim",
            json_body={"limit": limit},
        )

    async def report_delivery(
        self,
        delivery_id: str,
        payload: dict[str, Any],
    ) -> ApiResponse:
        return await self._request(
            "POST",
            f"/v1/deliveries/{delivery_id}/report",
            json_body=payload,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()
