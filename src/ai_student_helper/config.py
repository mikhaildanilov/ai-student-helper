import base64
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Настройки приложения, читаемые из переменных окружения и файла .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = (
        "postgresql+asyncpg://student_helper:student_helper@localhost:5432/student_helper"
    )
    rabbitmq_url: str = "amqp://student_helper:student_helper@localhost:5672/"
    bot_api_token: str = ""
    operator_api_token: str = ""
    telegram_bot_token: str = ""
    telegram_proxy_url: str = ""
    gigachat_credentials: str = ""
    gigachat_authorization_key: str = ""
    gigachat_client_id: str = ""
    gigachat_client_secret: str = ""
    gigachat_base_url: str = "https://gigachat.devices.sberbank.ru/api/v1"
    gigachat_scope: str = "GIGACHAT_API_PERS"
    gigachat_ca_bundle_file: Path | None = Path("docker/certs/russian_trusted_root_ca.cer")
    gigachat_verify_ssl_certs: bool = True
    embedding_model_id: str = "Qwen/Qwen3-Embedding-0.6B-int8-onnx"
    embedding_onnx_model_path: Path = Path("models/qwen3-embedding-0.6b-int8-onnx/model.onnx")
    embedding_tokenizer_path: Path = Path("models/qwen3-embedding-0.6b-int8-onnx/tokenizer")
    embedding_model_sha256: str = ""
    embedding_max_input_tokens: int = 32768
    onnx_execution_provider: str = "CPUExecutionProvider"
    onnx_intra_op_threads: int = 4
    documents_dir: Path = Path("data/documents")
    sources_path: Path = Path("data/sources.yaml")
    validation_cases_path: Path = Path("validation_cases.yaml")
    artifacts_dir: Path = Path("artifacts")
    prompts_dir: Path = Path("prompts")
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"
    bot_delivery_poll_interval: float = 2.0
    bot_claim_limit: int = 10
    metrics_host: str = "0.0.0.0"
    metrics_port: int = 9100
    dagster_metrics_port: int = 9100
    api_db_password: str = ""
    publisher_db_password: str = ""
    worker_db_password: str = ""
    dagster_db_password: str = ""
    grafana_db_password: str = ""
    log_level: str = "INFO"

    @property
    def resolved_gigachat_credentials(self) -> str:
        """Вернуть base64-credentials GigaChat из доступных переменных окружения."""

        if self.gigachat_credentials:
            return self.gigachat_credentials
        if self.gigachat_authorization_key:
            return self.gigachat_authorization_key
        if self.gigachat_client_id and self.gigachat_client_secret:
            raw = f"{self.gigachat_client_id}:{self.gigachat_client_secret}".encode()
            return base64.b64encode(raw).decode("ascii")
        return ""


@lru_cache
def get_settings() -> Settings:
    """Вернуть кешированный экземпляр настроек."""

    return Settings()
