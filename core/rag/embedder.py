"""Embedding 封装：支持 OpenAI 兼容 API 和本地 HuggingFace 模型。"""

from __future__ import annotations

import logging
import os
from typing import List
from chromadb import EmbeddingFunction

import openai

logger = logging.getLogger(__name__)


class HuggingFaceEmbedding(EmbeddingFunction):
    """直接用 transformers 加载 HuggingFace 模型做 mean-pooling，绕过 Ollama。

    BGE 系列标准做法：mean pooling + L2 normalize。
    支持设置 HF_ENDPOINT 镜像。"""

    def __init__(self, model_name: str, batch_size: int = 32):
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from transformers import AutoTokenizer, AutoModel
        import torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("从 HuggingFace 加载模型: %s [%s]", model_name, self._device)
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name).to(self._device)
        self._model.eval()
        self._batch_size = batch_size
        self._dim: int | None = None
        self._torch = torch

    def __call__(self, input: list[str]) -> list[list[float]]:
        if not input:
            return []
        all_vectors: list[list[float]] = []
        for i in range(0, len(input), self._batch_size):
            batch = input[i:i + self._batch_size]
            encoded = self._tokenizer(
                batch, padding=True, truncation=True,
                max_length=512, return_tensors="pt",
            )
            encoded = {k: v.to(self._device) for k, v in encoded.items()}
            with self._torch.no_grad():
                outputs = self._model(**encoded)
                hidden = outputs.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                pooled = self._torch.nn.functional.normalize(pooled, p=2, dim=1)
            all_vectors.extend(pooled.cpu().tolist())
        if self._dim is None and all_vectors:
            self._dim = len(all_vectors[0])
        return all_vectors


class QianwenEmbedding(EmbeddingFunction):
    """OpenAI 兼容 Embedding API 封装，实现 Chroma EmbeddingFunction 协议

    默认连接 Ollama 本地服务（nomic-embed-text）。
    也可通过 settings 切换为百炼 DashScope 等兼容 API。"""

    def __init__(
        self,
        api_base: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        batch_size: int = 25,
    ):
        from config.settings import settings
        self._client = openai.OpenAI(
            api_key=api_key or settings.EMBEDDING_API_KEY,
            base_url=api_base or settings.EMBEDDING_API_BASE,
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
                dim = self._dim or 768  # nomic-embed-text 默认 768 维
                batch_vecs = [[0.0] * dim for _ in batch]

            if not batch_vecs:
                continue

            if self._dim is None and batch_vecs[0]:
                self._dim = len(batch_vecs[0])

            all_vectors.extend(batch_vecs)

        return all_vectors
