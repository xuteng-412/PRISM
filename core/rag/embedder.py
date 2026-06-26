"""百炼 Embedding API 封装"""

from __future__ import annotations

import logging
from typing import List
from chromadb import EmbeddingFunction

import openai

logger = logging.getLogger(__name__)


class QianwenEmbedding(EmbeddingFunction):
    """百炼 (DashScope) Embedding API，实现 Chroma EmbeddingFunction 协议"""

    def __init__(
        self,
        api_base: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        batch_size: int = 25,
    ):
        from config.settings import settings
        self._client = openai.OpenAI(
            api_key=api_key or settings.OPENAI_API_KEY,
            base_url=api_base or settings.OPENAI_API_BASE,
        )
        self._model = model or settings.EMBEDDING_MODEL_NAME
        self._batch_size = batch_size
        self._dim: int | None = None

    def __call__(self, input: list[str]) -> list[list[float]]:
        if not input:
            return []

        all_vectors: list[list[float]] = []

        for i in range(0, len(input), self._batch_size):
            batch = input[i:i + self._batch_size]
            try:
                resp = self._client.embeddings.create(
                    model=self._model,
                    input=batch,
                )
                batch_vecs = [d.embedding for d in resp.data]
            except Exception:
                logger.error("百炼 Embedding API 调用失败，回退到零向量", exc_info=True)
                dim = self._dim or 1024
                batch_vecs = [[0.0] * dim for _ in batch]

            if not batch_vecs:
                continue

            if self._dim is None and batch_vecs[0]:
                self._dim = len(batch_vecs[0])

            all_vectors.extend(batch_vecs)

        return all_vectors
