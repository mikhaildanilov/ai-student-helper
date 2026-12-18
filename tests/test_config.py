from pathlib import Path

from ai_student_helper.config import Settings


def test_settings_read_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://u:p@db:5432/test")
    monkeypatch.setenv("RABBITMQ_URL", "amqp://u:p@mq:5672/")
    monkeypatch.setenv("BOT_API_TOKEN", "bot-secret")
    monkeypatch.setenv("OPERATOR_API_TOKEN", "operator-secret")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "telegram-secret")
    monkeypatch.setenv("TELEGRAM_PROXY_URL", "socks5://proxy:1080")
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "gigachat-secret")
    monkeypatch.setenv("GIGACHAT_BASE_URL", "https://gigachat.example/api/v1")
    monkeypatch.setenv("EMBEDDING_MODEL_ID", "Qwen/Qwen3-Embedding-0.6B-int8-onnx")
    monkeypatch.setenv("EMBEDDING_ONNX_MODEL_PATH", "/models/qwen/model.onnx")
    monkeypatch.setenv("EMBEDDING_TOKENIZER_PATH", "/models/qwen/tokenizer")
    monkeypatch.setenv("EMBEDDING_MODEL_SHA256", "abc123")
    monkeypatch.setenv("EMBEDDING_MAX_INPUT_TOKENS", "32768")
    monkeypatch.setenv("ONNX_EXECUTION_PROVIDER", "CPUExecutionProvider")
    monkeypatch.setenv("ONNX_INTRA_OP_THREADS", "2")
    monkeypatch.setenv("DOCUMENTS_DIR", "/srv/documents")
    monkeypatch.setenv("SOURCES_PATH", "/srv/sources.yaml")
    monkeypatch.setenv("ARTIFACTS_DIR", "/srv/artifacts")
    monkeypatch.setenv("PROMPTS_DIR", "/srv/prompts")

    settings = Settings(_env_file=None)

    assert settings.database_url == "postgresql+asyncpg://u:p@db:5432/test"
    assert settings.rabbitmq_url == "amqp://u:p@mq:5672/"
    assert settings.bot_api_token == "bot-secret"
    assert settings.operator_api_token == "operator-secret"
    assert settings.telegram_bot_token == "telegram-secret"
    assert settings.telegram_proxy_url == "socks5://proxy:1080"
    assert settings.gigachat_credentials == "gigachat-secret"
    assert settings.gigachat_base_url == "https://gigachat.example/api/v1"
    assert settings.embedding_model_id == "Qwen/Qwen3-Embedding-0.6B-int8-onnx"
    assert settings.embedding_onnx_model_path == Path("/models/qwen/model.onnx")
    assert settings.embedding_tokenizer_path == Path("/models/qwen/tokenizer")
    assert settings.embedding_model_sha256 == "abc123"
    assert settings.embedding_max_input_tokens == 32768
    assert settings.onnx_execution_provider == "CPUExecutionProvider"
    assert settings.onnx_intra_op_threads == 2
    assert settings.documents_dir == Path("/srv/documents")
    assert settings.sources_path == Path("/srv/sources.yaml")
    assert settings.artifacts_dir == Path("/srv/artifacts")
    assert settings.prompts_dir == Path("/srv/prompts")


def test_settings_default_paths() -> None:
    settings = Settings(_env_file=None)

    assert settings.documents_dir == Path("data/documents")
    assert settings.sources_path == Path("data/sources.yaml")
    assert settings.artifacts_dir == Path("artifacts")
    assert settings.prompts_dir == Path("prompts")
    assert settings.gigachat_ca_bundle_file == Path("docker/certs/russian_trusted_root_ca.cer")
    assert settings.telegram_proxy_url == ""
