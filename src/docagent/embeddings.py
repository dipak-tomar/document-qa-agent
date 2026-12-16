"""Text -> vector. Three interchangeable implementations behind one small interface.

HashEmbedder      no model, no network. Feature-hashed word unigrams + bigrams. This is
                  really a lexical (keyword) retriever in vector form: great for tests and
                  CI, weak on paraphrases ("vacation" vs "annual leave").
FastEmbedEmbedder local ONNX sentence-embedding model (default BAAI/bge-small-en-v1.5,
                  384 dims). Semantic, free, runs on CPU; downloads ~70 MB on first use.
OpenAIEmbedder    hosted embeddings (text-embedding-3-small), needs OPENAI_API_KEY.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

from docagent.config import Settings

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class HashEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vector(self, text: str) -> list[float]:
        tokens = _TOKEN.findall(text.lower())
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
        vec = np.zeros(self.dim, dtype=np.float32)
        for feature in features:
            # md5 instead of hash(): Python's hash() is randomised per process
            digest = int.from_bytes(hashlib.md5(feature.encode()).digest()[:8], "little")
            sign = 1.0 if digest & 1 else -1.0
            vec[(digest >> 1) % self.dim] += sign
        norm = np.linalg.norm(vec)
        return (vec / norm if norm else vec).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FastEmbedEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)
        self.name = f"fastembed:{model_name}"
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # bge models are trained with an instruction prefix for queries; fastembed applies it
        return next(iter(self._model.query_embed(text))).tolist()


class OpenAIEmbedder:
    def __init__(self, model_name: str = "text-embedding-3-small"):
        from langchain_openai import OpenAIEmbeddings

        self._client = OpenAIEmbeddings(model=model_name)
        self.name = f"openai:{model_name}"
        self.dim = len(self._client.embed_query("dimension probe"))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(text)


def get_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hash":
        return HashEmbedder()
    if settings.embedding_provider == "fastembed":
        return FastEmbedEmbedder(settings.embedding_model or "BAAI/bge-small-en-v1.5")
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(settings.embedding_model or "text-embedding-3-small")
    raise ValueError(f"unknown embedding provider {settings.embedding_provider!r}")
