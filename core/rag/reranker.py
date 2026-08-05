"""交叉编码器重排器：对初次检索结果做精细化相关度排序。

用法：
  from core.rag.reranker import Reranker
  reranker = Reranker(model_name="BAAI/bge-reranker-v2-m3")
  reranked = reranker.rerank(query, top_n_docs, top_k=3)

model_name="fake" 用于测试，基于 query-document 关键词重叠做模拟排序。
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

# 首次加载的标志，避免每次 rerank 都加载模型
_reranker_instance: Optional["_RealReranker"] = None


class _RealReranker:
    """封装 FlagEmbedding bge-reranker 模型加载和推理。"""

    def __init__(self, model_name: str):
        try:
            from FlagEmbedding import FlagReranker
            # 优先解析本地模型路径：已是目录直接用，否则从 HF 缓存解析（强制离线，不联网）。
            # 不能直接把仓库 id 传给 FlagReranker——transformers 4.57 的 _patch_mistral_regex
            # 会对非本地路径调用 model_info() 联网查元数据，导致本地有模型也走网络。
            local_path = model_name
            if not os.path.isdir(model_name):
                from huggingface_hub import snapshot_download
                local_path = snapshot_download(model_name, local_files_only=True)
            self._model = FlagReranker(local_path, use_fp16=True)
        except ImportError:
            raise ImportError(
                "请安装 FlagEmbedding: pip install FlagEmbedding"
            )
        self._model_name = model_name

    def compute_scores(self, query: str, documents: List[str]) -> List[float]:
        """计算每篇文档与 query 的相关度分数。"""
        pairs = [[query, doc] for doc in documents]
        return self._model.compute_score(pairs, normalize=True)


def _fake_keyword_score(query: str, document: str) -> float:
    """基于 query-document 关键词重叠的模拟分数（用于测试）。

    策略：
    1. 逐词匹配权重（加权，匹配越多分数越高）
    2. 对长文档倾向做惩罚（偏短文本更精确匹配）
    """
    if not query.strip():
        return 0.0

    query_chars = set(query)
    doc_chars = set(document)
    # Jaccard 相似度
    intersection = len(query_chars & doc_chars)
    union = len(query_chars | doc_chars)
    if union == 0:
        return 0.0

    return intersection / union


class Reranker:
    """交叉编码器重排器。

    支持 "fake" 模式用于测试（无外部依赖），
    真实模式使用 FlagEmbedding 的 bge-reranker 模型。
    """

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        """
        Args:
            model_name: 模型名称。"fake" 使用关键词重叠模拟，其余走 FlagEmbedding。
        """
        self._model_name = model_name
        self._is_fake = (model_name == "fake")

    def _load_real(self) -> _RealReranker:
        global _reranker_instance
        if _reranker_instance is None:
            _reranker_instance = _RealReranker(self._model_name)
        return _reranker_instance

    def rerank(
        self,
        query: str,
        documents: List[dict],
        top_k: int = 3,
    ) -> List[dict]:
        """对初次检索结果重排序，返回 top-k。

        Args:
            query: 用户查询
            documents: 初次检索结果 [{"id":..., "text":..., "score":...}, ...]
            top_k: 返回结果数

        Returns:
            重排序后的 top-k 文档（保持原结构，score 字段更新为重排分数）
        """
        if not documents:
            return []

        if not query.strip():
            return documents[:top_k]

        texts = [d["text"] for d in documents]

        if self._is_fake:
            scores = [_fake_keyword_score(query, t) for t in texts]
        else:
            try:
                real = self._load_real()
                scores = real.compute_scores(query, texts)
            except Exception:
                logger.warning("Reranker 模型加载失败，使用原始排序", exc_info=True)
                return documents[:top_k]

        # 按重排分数降序
        ranking = sorted(
            zip(documents, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        return [
            {"id": doc["id"], "text": doc["text"], "score": score}
            for doc, score in ranking[:top_k]
        ]
