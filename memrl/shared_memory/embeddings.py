"""Local embedders for MemRL candidate generation.

The reference retriever calls an OpenAI-compatible ``text-embedding-3-large``
endpoint. This product does not require that API. ``hashing-v1`` is a
deterministic hashed bag of tokens so cosine retrieval works offline. A
SentenceTransformers model is used when ``MEMRL_EMBED_MODEL`` names one and
the package can load it.

Cosine values from these local models are not on the reference embedding
scale, so ``reference_scale`` stays false. The 0.5 similarity cutoff was fit
for the reference embedder and is applied only when the embedder sets
``reference_scale``.
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Protocol


class Embedder(Protocol):
    name: str
    reference_scale: bool

    def embed(self, text: str) -> list[float]:
        ...


class HashingEmbedder:
    name = "hashing-v1"
    reference_scale = False

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        tokens = _tokens(text)
        if not tokens:
            tokens = ["empty"]
        for token in tokens:
            _accumulate(vector, token, 1.0)
        for left, right in zip(tokens, tokens[1:]):
            _accumulate(vector, left + " " + right, 0.5)
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class SentenceTransformerEmbedder:
    reference_scale = False

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self._model = SentenceTransformer(model_name)

    def embed(self, text: str) -> list[float]:
        vector = self._model.encode(text or "", normalize_embeddings=True)
        return [float(value) for value in vector]


def build_embedder(model: str | None = None) -> Embedder:
    requested = (model or os.environ.get("MEMRL_EMBED_MODEL") or "hashing-v1").strip()
    if not requested or requested == "hashing-v1":
        return HashingEmbedder()
    try:
        return SentenceTransformerEmbedder(requested)
    except Exception as error:
        fallback = HashingEmbedder()
        fallback.fallback_reason = f"could not load embedder {requested}: {error}"
        return fallback


def _tokens(text: str) -> list[str]:
    words: list[str] = []
    current: list[str] = []
    for char in text.lower():
        if char.isalnum() or char in {"_", "/", "-"}:
            current.append(char)
        elif current:
            words.append("".join(current))
            current = []
    if current:
        words.append("".join(current))
    return words


def _accumulate(vector: list[float], token: str, weight: float) -> None:
    digest = hashlib.blake2s(token.encode(), digest_size=8).digest()
    bucket = int.from_bytes(digest[:4], "little") % len(vector)
    sign = 1.0 if digest[4] % 2 == 0 else -1.0
    vector[bucket] += sign * weight
