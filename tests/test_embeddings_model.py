from pathlib import Path

import numpy as np
import pytest

from ai_student_helper.config import Settings
from ai_student_helper.rag.client import GigaChatClient, ModelPermanentError
from ai_student_helper.rag.embeddings import EMBEDDING_DIMENSION, OnnxEmbeddingModel


class FakeEncoding:
    def __init__(self) -> None:
        self.ids = [1, 2, 3]
        self.attention_mask = [1, 1, 1]


class FakeTokenizer:
    def token_to_id(self, token: str) -> int:
        return 0

    def encode(self, text: str) -> FakeEncoding:
        return FakeEncoding()


def make_settings(tmp_path: Path, **overrides) -> Settings:
    defaults = {
        "embedding_onnx_model_path": tmp_path / "missing.onnx",
        "embedding_tokenizer_path": tmp_path / "missing-tokenizer",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


async def test_missing_onnx_model_is_permanent_error(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model = OnnxEmbeddingModel(make_settings(tmp_path))
    monkeypatch.setattr(model, "_load_tokenizer", lambda: FakeTokenizer())

    with pytest.raises(ModelPermanentError) as error:
        await model.embed(["текст"])

    assert error.value.error_code == "EMBEDDING_MODEL_UNAVAILABLE"


async def test_corrupted_onnx_model_is_permanent_error(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"not-an-onnx-model")
    model = OnnxEmbeddingModel(make_settings(tmp_path, embedding_onnx_model_path=model_file))
    monkeypatch.setattr(model, "_load_tokenizer", lambda: FakeTokenizer())

    with pytest.raises(ModelPermanentError) as error:
        await model.embed(["текст"])

    assert error.value.error_code == "EMBEDDING_MODEL_UNAVAILABLE"


async def test_missing_tokenizer_is_permanent_error(tmp_path: Path) -> None:
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"not-an-onnx-model")
    model = OnnxEmbeddingModel(make_settings(tmp_path, embedding_onnx_model_path=model_file))

    with pytest.raises(ModelPermanentError) as error:
        await model.count_tokens(["текст"])

    assert error.value.error_code == "EMBEDDING_MODEL_UNAVAILABLE"


def test_missing_onnx_model_artifact_sha_is_permanent_error(
    tmp_path: Path,
) -> None:
    model = OnnxEmbeddingModel(make_settings(tmp_path))

    with pytest.raises(ModelPermanentError) as error:
        _ = model.artifact_sha256

    assert error.value.error_code == "EMBEDDING_MODEL_UNAVAILABLE"


async def test_local_onnx_embedding_is_normalized_1024_without_gigachat_embeddings(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"fake-onnx-bytes")

    class FakeSession:
        def get_inputs(self) -> list[object]:
            return []

        def run(self, output_names, feed) -> list[np.ndarray]:
            batch, length = feed["input_ids"].shape
            hidden = np.zeros((batch, length, EMBEDDING_DIMENSION), dtype=np.float32)
            hidden[:, -1, 0] = 3.0
            hidden[:, -1, 1] = 4.0
            return [hidden]

    model = OnnxEmbeddingModel(
        make_settings(
            tmp_path,
            embedding_onnx_model_path=model_file,
            embedding_max_input_tokens=10,
        )
    )
    monkeypatch.setattr(model, "_load_tokenizer", lambda: FakeTokenizer())
    monkeypatch.setattr(model, "_load_model", lambda: FakeSession())

    vectors = await model.embed(["один", "два"])
    token_counts = await model.count_tokens(["один"])

    assert len(vectors) == 2
    assert all(len(vector) == EMBEDDING_DIMENSION for vector in vectors)
    assert vectors[0][0] == pytest.approx(0.6)
    assert vectors[0][1] == pytest.approx(0.8)
    assert sum(value * value for value in vectors[0]) == pytest.approx(1.0)
    assert token_counts == [3]
    assert not hasattr(GigaChatClient, "embed")
    assert not hasattr(GigaChatClient, "embeddings")


def test_configured_artifact_sha256_mismatch_is_permanent_error(tmp_path: Path) -> None:
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"model-bytes")
    model = OnnxEmbeddingModel(
        make_settings(
            tmp_path,
            embedding_onnx_model_path=model_file,
            embedding_model_sha256="wrong-sha",
        )
    )

    with pytest.raises(ModelPermanentError) as error:
        _ = model.artifact_sha256

    assert error.value.error_code == "EMBEDDING_ARTIFACT_MISMATCH"
