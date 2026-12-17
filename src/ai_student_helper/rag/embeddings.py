import asyncio
import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from ai_student_helper.config import Settings
from ai_student_helper.rag.client import ModelPermanentError, ModelTransientError

EMBEDDING_DIMENSION = 1024
PAD_TOKEN = "<|endoftext|>"


class EmbeddingModel(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def artifact_sha256(self) -> str: ...

    @property
    def max_input_tokens(self) -> int: ...

    async def count_tokens(self, texts: list[str]) -> list[int]: ...

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ModelPermanentError("EMBEDDING_MODEL_UNAVAILABLE") from exc
    return digest.hexdigest()


class OnnxEmbeddingModel:
    """Локальная int8 ONNX-модель Qwen3-Embedding с токенизатором Qwen."""

    def __init__(self, settings: Settings) -> None:
        self._model_id = settings.embedding_model_id
        self._model_path = settings.embedding_onnx_model_path
        self._tokenizer_path = settings.embedding_tokenizer_path
        self._configured_sha256 = settings.embedding_model_sha256
        self._max_input_tokens = settings.embedding_max_input_tokens
        self._execution_provider = settings.onnx_execution_provider
        self._intra_op_threads = settings.onnx_intra_op_threads
        self._compiled_tokenizer = None
        self._session: ort.InferenceSession | None = None
        self._artifact_sha256: str | None = None
        self._kv_heads: int | None = None
        self._head_dim: int | None = None
        self._pad_token_id: int | None = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def max_input_tokens(self) -> int:
        return self._max_input_tokens

    @property
    def artifact_sha256(self) -> str:
        if self._artifact_sha256 is None:
            if self._configured_sha256:
                actual = _sha256_file(self._model_path)
                if actual != self._configured_sha256:
                    raise ModelPermanentError("EMBEDDING_ARTIFACT_MISMATCH")
                self._artifact_sha256 = actual
            else:
                self._artifact_sha256 = _sha256_file(self._model_path)
        return self._artifact_sha256

    def _tokenizer_file(self) -> Path:
        if self._tokenizer_path.is_dir():
            return self._tokenizer_path / "tokenizer.json"
        return self._tokenizer_path

    def _load_tokenizer(self):
        if self._compiled_tokenizer is None:
            try:
                tokenizer = Tokenizer.from_file(str(self._tokenizer_file()))
                compiled = tokenizer.compile()
            except (OSError, ValueError) as exc:
                raise ModelPermanentError("EMBEDDING_MODEL_UNAVAILABLE") from exc
            pad_token_id = compiled.token_to_id(PAD_TOKEN)
            if pad_token_id is None:
                raise ModelPermanentError("EMBEDDING_MODEL_UNAVAILABLE")
            self._pad_token_id = pad_token_id
            self._compiled_tokenizer = compiled
        return self._compiled_tokenizer

    def _load_model(self) -> ort.InferenceSession:
        if self._session is None:
            artifact_sha256 = self.artifact_sha256
            if self._configured_sha256 and artifact_sha256 != self._configured_sha256:
                raise ModelPermanentError("EMBEDDING_ARTIFACT_MISMATCH")
            try:
                options = ort.SessionOptions()
                options.intra_op_num_threads = self._intra_op_threads
                session = ort.InferenceSession(
                    str(self._model_path),
                    sess_options=options,
                    providers=[self._execution_provider],
                )
            except Exception as exc:
                raise ModelPermanentError("EMBEDDING_MODEL_UNAVAILABLE") from exc
            for model_input in session.get_inputs():
                if model_input.name.startswith("past_key_values."):
                    shape = model_input.shape
                    if len(shape) >= 4:
                        if isinstance(shape[1], int):
                            self._kv_heads = shape[1]
                        if isinstance(shape[3], int):
                            self._head_dim = shape[3]
                    break
            if self._kv_heads is None or self._head_dim is None:
                self._kv_heads = 8
                self._head_dim = 128
            self._session = session
        return self._session

    def _count_tokens_sync(self, texts: list[str]) -> list[int]:
        tokenizer = self._load_tokenizer()
        return [len(tokenizer.encode(text).ids) for text in texts]

    async def count_tokens(self, texts: list[str]) -> list[int]:
        if not texts:
            return []
        return await asyncio.to_thread(self._count_tokens_sync, texts)

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        tokenizer = self._load_tokenizer()
        session = self._load_model()
        encodings = [tokenizer.encode(text) for text in texts]
        lengths = [len(encoding.ids) for encoding in encodings]
        if any(length > self._max_input_tokens for length in lengths):
            raise ModelPermanentError("EMBEDDING_INPUT_TOO_LONG")
        max_length = max(max(lengths), 1)
        batch_size = len(texts)
        pad_token_id = self._pad_token_id if self._pad_token_id is not None else 0
        input_ids = np.full(
            (batch_size, max_length),
            pad_token_id,
            dtype=np.int64,
        )
        attention_mask = np.zeros((batch_size, max_length), dtype=np.int64)
        for index, encoding in enumerate(encodings):
            ids = np.asarray(encoding.ids, dtype=np.int64)
            input_ids[index, : len(ids)] = ids
            attention_mask[index, : len(ids)] = 1
        position_ids = np.maximum(
            np.cumsum(attention_mask, axis=1) - 1,
            0,
        ).astype(np.int64)
        feed: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
        kv_heads = self._kv_heads if self._kv_heads is not None else 8
        head_dim = self._head_dim if self._head_dim is not None else 128
        for model_input in session.get_inputs():
            if model_input.name.startswith("past_key_values."):
                feed[model_input.name] = np.zeros(
                    (batch_size, kv_heads, 0, head_dim),
                    dtype=np.float32,
                )
        try:
            outputs = session.run(None, feed)
        except Exception as exc:
            raise ModelTransientError("EMBEDDING_INFERENCE_FAILED") from exc
        last_hidden_state = outputs[0]
        if last_hidden_state.ndim != 3 or last_hidden_state.shape[2] != EMBEDDING_DIMENSION:
            raise ModelPermanentError("EMBEDDING_DIMENSION_MISMATCH")
        last_indices = np.sum(attention_mask, axis=1) - 1
        vectors = last_hidden_state[
            np.arange(batch_size),
            last_indices,
        ].astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms <= 0) or not np.all(np.isfinite(vectors)):
            raise ModelPermanentError("EMBEDDING_INVALID_OUTPUT")
        normalized = vectors / norms
        return [vector.tolist() for vector in normalized]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._embed_sync, texts)
