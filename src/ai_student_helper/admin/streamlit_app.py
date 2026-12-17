from datetime import date, datetime
from typing import Any

import httpx
import streamlit as st

from ai_student_helper.config import Settings, get_settings

PAGES = (
    "Список запросов",
    "Карточка запроса и поиск",
    "Ответ и доставка",
    "Сборки корпуса",
)


class AdminApiClientError(Exception):
    def __init__(self, error_code: str) -> None:
        super().__init__(error_code)
        self.error_code = error_code


class AdminApiClient:
    """Read-only HTTP-клиент административных GET-маршрутов FastAPI."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        client: httpx.Client | None = None,
        timeout: float = 15.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._token = token
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=self._base_url,
            timeout=timeout,
        )

    def _get(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            response = self._client.get(
                f"{self._base_url}{path}",
                params=params,
                headers={"Authorization": f"Bearer {self._token}"},
            )
        except httpx.HTTPError as exc:
            raise AdminApiClientError("API_UNAVAILABLE") from exc
        if response.status_code >= 400:
            try:
                data = response.json()
                code = data.get("error_code", "API_ERROR")
            except ValueError:
                code = "API_ERROR"
            raise AdminApiClientError(str(code))
        data = response.json()
        return data if isinstance(data, dict) else {}

    def list_queries(
        self,
        *,
        created_from: datetime | None = None,
        created_to: datetime | None = None,
        mode: str | None = None,
        status: str | None = None,
        outcome: str | None = None,
        corpus_version_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
        reveal_personal_data: bool = False,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "limit": limit,
            "offset": offset,
            "reveal_personal_data": reveal_personal_data,
        }
        if created_from is not None:
            params["created_from"] = created_from.isoformat()
        if created_to is not None:
            params["created_to"] = created_to.isoformat()
        if mode is not None:
            params["mode"] = mode
        if status is not None:
            params["status"] = status
        if outcome is not None:
            params["outcome"] = outcome
        if corpus_version_id is not None:
            params["corpus_version_id"] = corpus_version_id
        return self._get("/v1/admin/queries", params=params)

    def get_query_trace(
        self,
        query_id: str,
        *,
        reveal_personal_data: bool = False,
    ) -> dict[str, Any]:
        return self._get(
            f"/v1/admin/queries/{query_id}/trace",
            params={"reveal_personal_data": reveal_personal_data},
        )

    def list_corpora(self) -> dict[str, Any]:
        return self._get("/v1/admin/corpora")

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


def _date_range_payload(
    date_from: date | None,
    date_to: date | None,
) -> tuple[datetime | None, datetime | None]:
    start = datetime.combine(date_from, datetime.min.time()) if date_from is not None else None
    end = datetime.combine(date_to, datetime.max.time()) if date_to is not None else None
    return start, end


def render_query_list(api: AdminApiClient) -> None:
    st.subheader("Список запросов")
    left, right = st.columns(2)
    date_from = left.date_input("С даты", value=None)
    date_to = right.date_input("До даты", value=None)
    mode = left.selectbox("Режим", ["Все", "private", "inline"])
    status = right.selectbox(
        "Статус",
        ["Все", "preparing", "accepted", "processing", "completed", "failed"],
    )
    outcome = left.selectbox(
        "Исход",
        [
            "Все",
            "answered",
            "partial",
            "insufficient_evidence",
            "needs_clarification",
            "conflicting_sources",
        ],
    )
    reveal = st.checkbox("Показать персональные данные и исходный вопрос")
    if st.button("Обновить список"):
        st.session_state["queries_refresh"] = True
    created_from, created_to = _date_range_payload(date_from, date_to)
    try:
        payload = api.list_queries(
            created_from=created_from,
            created_to=created_to,
            mode=None if mode == "Все" else mode,
            status=None if status == "Все" else status,
            outcome=None if outcome == "Все" else outcome,
            limit=100,
            reveal_personal_data=reveal,
        )
    except AdminApiClientError as exc:
        st.error(f"Не удалось загрузить запросы: {exc.error_code}")
        return
    rows = []
    for item in payload.get("queries", []):
        rows.append(
            {
                "query_id": item["query_id"],
                "время": item["created_at"],
                "режим": item["mode"],
                "статус": item["status"],
                "исход": item.get("outcome"),
                "сборка": item.get("corpus_version"),
                "доставка": item.get("delivery_status"),
                "telegram_user_id": item.get("telegram_user_id"),
                "вопрос": (
                    item.get("original_text")
                    if reveal and item.get("original_text") is not None
                    else "скрыто"
                ),
            }
        )
    st.caption(f"Всего запросов: {payload.get('total', len(rows))}")
    st.dataframe(rows, use_container_width=True)


def render_query_card(api: AdminApiClient) -> None:
    st.subheader("Карточка запроса и поиск")
    query_id = st.text_input("query_id", key="card_query_id")
    reveal = st.checkbox(
        "Показать персональные данные и исходный вопрос",
        key="card_reveal",
    )
    if not query_id and not st.session_state.get("card_loaded"):
        return
    if st.button("Загрузить карточку", key="card_load"):
        st.session_state["card_loaded"] = True
    if not query_id:
        return
    try:
        trace = api.get_query_trace(
            query_id,
            reveal_personal_data=reveal,
        )
    except AdminApiClientError as exc:
        st.error(f"Не удалось загрузить карточку: {exc.error_code}")
        return
    query = trace["query"]
    left, right = st.columns(2)
    left.text_input(
        "Исходный вопрос",
        value=(
            query.get("original_text")
            if reveal and query.get("original_text") is not None
            else "скрыто"
        ),
        disabled=True,
    )
    right.write(
        {
            "режим": query["mode"],
            "статус": query["status"],
            "сборка": query.get("corpus_version"),
            "граница истории": query.get("context_before_seq"),
        }
    )
    runs = trace.get("retrieval_runs", [])
    if runs:
        for run in runs:
            st.write("Поиск")
            st.json(
                {
                    "search_text": run["search_text"],
                    "original_search_text": run["original_search_text"],
                    "rephrased": run["rephrased"],
                    "search_token_count": run["search_token_count"],
                    "strategy": run["strategy"],
                    "chunk_top_k": run["chunk_top_k"],
                    "top_k": run["top_k"],
                    "chunker_version": run["chunker_version"],
                }
            )
            candidates = [
                {
                    "clause_id": candidate["clause_id"],
                    "clause_ref": candidate["clause_ref"],
                    "chunk_id": candidate["chunk_id"],
                    "chunk_index": candidate["chunk_index"],
                    "rank": candidate["rank"],
                    "distance": candidate["distance"],
                    "clause_rank": candidate["clause_rank"],
                    "included_in_prompt": candidate["included_in_prompt"],
                    "cited_in_answer": candidate["cited_in_answer"],
                    "reject_reason": candidate["reject_reason"],
                }
                for candidate in run.get("candidates", [])
            ]
            st.dataframe(candidates, use_container_width=True)
    else:
        st.info("Поиск по запросу не выполнялся")
    if trace.get("rag_config") is not None:
        with st.expander("Конфигурация RAG"):
            st.json(trace["rag_config"])


def render_answer_and_delivery(api: AdminApiClient) -> None:
    st.subheader("Ответ и доставка")
    query_id = st.text_input("query_id", key="answer_query_id")
    reveal = st.checkbox("Показать персональные данные", key="answer_reveal")
    if not query_id:
        return
    try:
        trace = api.get_query_trace(
            query_id,
            reveal_personal_data=reveal,
        )
    except AdminApiClientError as exc:
        st.error(f"Не удалось загрузить ответ: {exc.error_code}")
        return
    answer = trace.get("answer")
    st.write("Ответ")
    if answer is None:
        st.info("Ответ ещё не сохранён")
    else:
        st.write(
            {
                "outcome": answer["outcome"],
                "reason_code": answer.get("reason_code"),
                "clarification_question": answer.get("clarification_question"),
            }
        )
        st.text(answer["answer_text"])
        claims = []
        citations = []
        for claim in answer.get("claims", []):
            claims.append(
                {
                    "position": claim["position"],
                    "claim_id": claim["claim_id"],
                    "text": claim["text"],
                }
            )
            for citation in claim.get("citations", []):
                citations.append(
                    {
                        "claim_position": claim["position"],
                        "clause_ref": citation["clause_ref"],
                        "document_title": citation["document_title"],
                        "quote": citation["quote"],
                    }
                )
        st.write("Тезисы")
        st.dataframe(claims, use_container_width=True)
        st.write("Цитаты")
        st.dataframe(citations, use_container_width=True)
    st.write("Ошибки попыток и длительности")
    attempts = [
        {
            "attempt_no": attempt["attempt_no"],
            "status": attempt["status"],
            "error_code": attempt["error_code"],
            "timings_ms": attempt["timings_ms"],
            "started_at": attempt["started_at"],
            "finished_at": attempt["finished_at"],
        }
        for attempt in trace.get("attempts", [])
    ]
    st.dataframe(attempts, use_container_width=True)
    st.write("Доставка")
    delivery = trace.get("delivery")
    if delivery is None:
        st.info("Доставка не создавалась")
    else:
        st.json(delivery)


def render_corpora(api: AdminApiClient) -> None:
    st.subheader("Сборки корпуса")
    try:
        payload = api.list_corpora()
    except AdminApiClientError as exc:
        st.error(f"Не удалось загрузить сборки: {exc.error_code}")
        return
    st.write(
        {
            "активный снимок": payload.get("active_corpus_version_id"),
        }
    )
    for corpus in payload.get("corpora", []):
        title = (
            f"{corpus['version_label']} — {corpus['status']}"
            f"{' (активный)' if corpus['is_active'] else ''}"
        )
        with st.expander(title):
            st.json(
                {
                    "corpus_version_id": corpus["corpus_version_id"],
                    "fingerprint": corpus["fingerprint"],
                    "embedding_model_id": corpus["embedding_model_id"],
                    "embedding_artifact_sha256": corpus["embedding_artifact_sha256"],
                    "chunker_version": corpus["chunker_version"],
                    "created_at": corpus["created_at"],
                    "activated_at": corpus["activated_at"],
                    "dagster_run_id": corpus["dagster_run_id"],
                }
            )
            st.write("Документы снимка")
            st.dataframe(
                [
                    {
                        "document_key": document["document_key"],
                        "title": document["title"],
                        "official_url": document["official_url"],
                        "content_hash": document["content_hash"],
                        "extraction_status": document["extraction_status"],
                    }
                    for document in corpus.get("documents", [])
                ],
                use_container_width=True,
            )
            st.write("Отчёт валидации")
            st.json(corpus.get("validation_report"))


def build_admin_client(settings: Settings) -> AdminApiClient:
    return AdminApiClient(
        settings.api_base_url,
        settings.operator_api_token,
    )


def main() -> None:
    """Точка входа панели оператора Streamlit (только чтение)."""

    st.set_page_config(page_title="Помощник студента — оператор", layout="wide")
    settings = get_settings()
    api = build_admin_client(settings)
    try:
        page = st.sidebar.radio("Раздел", PAGES)
        st.title("Панель оператора")
        if page == PAGES[0]:
            render_query_list(api)
        elif page == PAGES[1]:
            render_query_card(api)
        elif page == PAGES[2]:
            render_answer_and_delivery(api)
        else:
            render_corpora(api)
    finally:
        api.close()


if __name__ == "__main__":
    main()
