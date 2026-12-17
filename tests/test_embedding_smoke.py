import os
from pathlib import Path

import numpy as np
import pytest

from ai_student_helper.config import Settings
from ai_student_helper.rag.embeddings import EMBEDDING_DIMENSION, OnnxEmbeddingModel

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_EMBEDDING_SMOKE") != "1",
    reason="Smoke-тест ONNX-модели запускается только с RUN_EMBEDDING_SMOKE=1",
)


async def test_qwen_onnx_embedding_real_smoke() -> None:
    settings = Settings(
        _env_file=ROOT / ".env",
        embedding_onnx_model_path=ROOT / "models" / "qwen3-embedding-0.6b-int8-onnx" / "model.onnx",
        embedding_tokenizer_path=ROOT / "models" / "qwen3-embedding-0.6b-int8-onnx" / "tokenizer",
    )
    model = OnnxEmbeddingModel(settings)
    token_counts = await model.count_tokens(["проверка", "перенос пересдачи"])
    assert token_counts[0] > 0
    assert token_counts[1] > token_counts[0]

    vectors = await model.embed(["проверка", "перенос пересдачи"])
    assert len(vectors) == 2
    assert len(vectors[0]) == EMBEDDING_DIMENSION
    assert len(vectors[1]) == EMBEDDING_DIMENSION
    assert np.linalg.norm(vectors[0]) == pytest.approx(1.0, abs=1e-4)
    assert np.linalg.norm(vectors[1]) == pytest.approx(1.0, abs=1e-4)
    assert model.model_id == settings.embedding_model_id
    assert model.artifact_sha256
