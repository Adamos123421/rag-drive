"""Embedding backends.

Each backend exposes the tokenizer of its own model, and chunking uses it, so chunk
sizes are measured in exactly the tokens the embedding model counts.

- openai (default): text-embedding-3-small through the API, tokenised with tiktoken.
- local: a sentence-transformers model on CPU (pip install ".[local]", pulls PyTorch).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .config import Settings, secret

OPENAI_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}
# pgvector's HNSW index handles `vector` columns up to 2000 dimensions.
MAX_INDEXED_DIMENSIONS = 2000


class TiktokenTokenizer:
    """Gives tiktoken the call shape chunking uses: character offsets per token."""

    def __init__(self, encoding):
        self.encoding = encoding

    def __call__(self, text: str, **_ignored) -> dict:
        tokens = self.encoding.encode(text, disallowed_special=())
        decoded, starts = self.encoding.decode_with_offsets(tokens)
        if decoded != text:  # tiktoken is lossless on valid text; guard anyway
            raise ValueError("Tokenizer round-trip changed the text")
        ends = starts[1:] + [len(text)]
        return {"offset_mapping": list(zip(starts, ends))}


class OpenAIEmbedder:
    MAX_INPUT_TOKENS = 8191
    BATCH_SIZE = 128

    def __init__(
        self, model: str, dimensions: int | None = None, api_key: str | None = None, client=None
    ):
        import tiktoken

        self.model_name = model
        self.dimensions = dimensions
        self._api_key = api_key
        self._client = client
        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        self.tokenizer = TiktokenTokenizer(encoding)
        self.dim = dimensions or OPENAI_DIMENSIONS.get(model) or 0
        if not self.dim:
            raise ValueError(f"Unknown size for {model}: set OPENAI_EMBEDDING_DIMENSIONS.")
        if self.dim > MAX_INDEXED_DIMENSIONS:
            raise ValueError(
                f"{model} returns {self.dim}-dimension vectors; pgvector indexes at most "
                f"{MAX_INDEXED_DIMENSIONS}. Set OPENAI_EMBEDDING_DIMENSIONS=1536 (or lower)."
            )

    @property
    def client(self):
        if self._client is None:  # created on first use, so the app starts without a key
            from openai import OpenAI

            self._client = OpenAI(api_key=self._api_key) if self._api_key else OpenAI()
        return self._client

    def check_chunk_size(self, chunk_tokens: int) -> None:
        if chunk_tokens > self.MAX_INPUT_TOKENS:
            raise ValueError(f"CHUNK_TOKENS={chunk_tokens} exceeds {self.MAX_INPUT_TOKENS}.")

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH_SIZE):
            vectors.extend(self._embed(texts[start : start + self.BATCH_SIZE]))
        return _normalise(np.asarray(vectors, dtype=np.float32).reshape(len(texts), self.dim))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(np.asarray(self._embed([text]), dtype=np.float32))[0]

    def _embed(self, batch: list[str]) -> list[list[float]]:
        extra = {"dimensions": self.dimensions} if self.dimensions else {}
        response = self.client.embeddings.create(model=self.model_name, input=batch, **extra)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


class LocalEmbedder:
    """sentence-transformers on CPU: no API key, no per-call cost, ~0.5 GB model download."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.tokenizer = self.model.tokenizer
        get_dim = getattr(self.model, "get_embedding_dimension", None) or (
            self.model.get_sentence_embedding_dimension  # sentence-transformers < 5
        )
        self.dim = int(get_dim())
        self.max_seq_length = int(self.model.max_seq_length)
        # E5 models were trained with these prefixes; using them noticeably improves retrieval.
        is_e5 = "e5" in model_name.lower()
        self._passage_prefix = "passage: " if is_e5 else ""
        self._query_prefix = "query: " if is_e5 else ""

    def check_chunk_size(self, chunk_tokens: int) -> None:
        # Leave room for the prefix and the special tokens the model adds.
        if chunk_tokens + 16 > self.max_seq_length:
            raise ValueError(
                f"CHUNK_TOKENS={chunk_tokens} is too large for {self.model_name} "
                f"(max {self.max_seq_length - 16})."
            )

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([self._passage_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self._query_prefix + text])[0]

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def get_embedder(settings: Settings):
    if settings.embedding_backend == "local":
        return _local(settings.local_embedding_model)
    return _openai(
        settings.openai_embedding_model,
        settings.openai_embedding_dimensions,
        secret(settings.openai_api_key),
    )


@lru_cache
def _local(model_name: str) -> LocalEmbedder:
    return LocalEmbedder(model_name)


@lru_cache
def _openai(model: str, dimensions: int | None, api_key: str | None) -> OpenAIEmbedder:
    return OpenAIEmbedder(model, dimensions, api_key)
