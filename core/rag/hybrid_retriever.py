"""混合检索器：稠密向量 + BM25 → RRF 融合 → 外部 API fallback → top-k 文本片段"""

from __future__ import annotations

import logging
from typing import List, Dict, Optional, Tuple, TYPE_CHECKING

from core.rag.bm25_index import BM25Index
from core.rag.chroma_store import ChromaStore
from core.rag.query_classifier import QueryClassifier, QueryClassification

if TYPE_CHECKING:
    from core.rag.external_retriever import ExternalRetriever
    from core.rag.hyde import HyDEHypothesisGenerator
    from core.rag.reranker import Reranker

logger = logging.getLogger(__name__)

RRF_K = 60  # RRF 融合参数


class HybridRetriever:
    """混合检索器

    流程：LLM 分类 → Chroma 稠密 + BM25 关键词 → RRF 融合 → 外部 API fallback → top-k 文本
    """

    def __init__(
        self,
        chroma_store: ChromaStore,
        bm25_index: BM25Index,
        classifier: Optional[QueryClassifier] = None,
        source_weights: Optional[Dict[str, float]] = None,
        external_retriever: Optional["ExternalRetriever"] = None,
        hyde_generator: Optional["HyDEHypothesisGenerator"] = None,
        reranker: Optional["Reranker"] = None,
    ):
        self._chroma = chroma_store
        self._bm25 = bm25_index
        self._classifier = classifier
        self._source_weights = source_weights or {}
        self._external = external_retriever
        self._hyde = hyde_generator
        self._reranker = reranker

    # ── 公开 API ──────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 3, use_reranker: bool = True) -> List[str]:
        """主检索入口，返回文本片段列表"""
        combined = self.retrieve_with_ids(query, top_k=top_k, use_reranker=use_reranker)
        results = [item["text"] for item in combined]

        # 外部 API fallback（知识库未覆盖内容 → Tavily 实时搜索）
        if self._external is not None:
            try:
                supplements = self._external.search(query, results)
                if supplements:
                    results = results + supplements
                    logger.info("外部 API fallback 命中: query=%.50s..., 补充 %d 条",
                                query, len(supplements))
            except Exception:
                logger.warning("外部 API fallback 执行失败", exc_info=True)

        return results

    def retrieve_with_ids(
        self, query: str, top_k: int = 3, use_reranker: bool = True,
    ) -> List[dict]:
        """检索入口，返回带 doc ID 的结构化结果。用于评估。

        当 use_reranker=True 且 Reranker 已配置时：
        1. 从 dense+BM25 各取 15 篇 → RRF 融合到 15 篇粗筛
        2. 交叉编码器重排 15 → top_k 精筛

        Args:
            query: 用户查询
            top_k: 最终返回文档数
            use_reranker: 是否启用重排（需要 self._reranker 已配置）

        Returns:
            [{"id": "doc_xxx", "text": "...", "score": 0.85}, ...]
        """
        if not query.strip():
            return []

        rerank_enabled = use_reranker and self._reranker is not None
        pool_multiplier = 5 if rerank_enabled else 3

        # 双路粗筛（Reranker 启用时用更大的候选池）
        dense_docs = self._search_chroma(
            query, top_k=top_k * pool_multiplier, chroma_filter={})
        bm25_docs = self._search_bm25(
            query, top_k=top_k * pool_multiplier, bm25_filter={})

        # RRF 融合
        fused_top = max(top_k * pool_multiplier, 15) if rerank_enabled else top_k
        fused = self._rrf_fuse(dense_docs, bm25_docs, top_k=fused_top)

        # 交叉编码器精排
        if rerank_enabled:
            fused = self._reranker.rerank(query, fused, top_k=top_k)

        return fused

    def retrieve_dense_only(self, query: str, top_k: int = 3) -> List[dict]:
        """Chroma-only 检索，无分类器过滤、无融合。消融实验用。

        Returns:
            [{"id": "doc_xxx", "text": "...", "score": 0.85}, ...]
        """
        if not query.strip():
            return []
        return self._search_chroma(query, top_k=top_k, chroma_filter={})

    def retrieve_sparse_only(self, query: str, top_k: int = 3) -> List[dict]:
        """BM25-only 检索，无分类器过滤、无融合。消融实验用。

        Returns:
            [{"id": "doc_xxx", "text": "...", "score": 0.85}, ...]
        """
        if not query.strip():
            return []
        return self._search_bm25(query, top_k=top_k, bm25_filter={})

    def retrieve_with_hyde(self, query: str, top_k: int = 3) -> List[dict]:
        """四路 RRF 融合检索：原 query dense + sparse + HyDE dense → RRF → top-k。

        与 retrieve_with_ids 的区别：
        多一路 HyDE 假设文档 → Chroma dense 检索，弥补短查询与长文档的语义鸿沟。

        Returns:
            [{"id": "doc_xxx", "text": "...", "score": 0.85}, ...]
        """
        if not query.strip():
            return []

        if self._hyde is None:
            # 没有 HyDE 生成器 → 退化为普通三路
            logger.debug("HyDE generator not configured, falling back to standard retrieval")
            return self.retrieve_with_ids(query, top_k=top_k)

        # 原 query 双路
        dense_docs = self._search_chroma(query, top_k=top_k * 3, chroma_filter={})
        bm25_docs = self._search_bm25(query, top_k=top_k * 3, bm25_filter={})

        # HyDE 假设文档 → Chroma dense
        try:
            hypothesis = self._hyde.generate(query)
            hyde_dense = self._search_chroma(hypothesis, top_k=top_k * 3, chroma_filter={})
        except Exception:
            logger.warning("HyDE 假设文档生成失败，跳过 HyDE 路", exc_info=True)
            hyde_dense = []

        # 四路 RRF 融合
        return self._rrf_fuse_multi([dense_docs, bm25_docs, hyde_dense], top_k=top_k)

    # ── 内部分类与过滤 ──────────────────────────────────────

    def _build_filter(self, classification: QueryClassification) -> dict:
        """根据分类结果构建过滤条件"""
        filt: dict = {}
        src = classification.source

        if src == "private":
            filt["source"] = "private"
        elif src == "public":
            filt["source"] = "public"
        # src="both" 或 "all" → 不过滤 source

        if classification.categories:
            filt["categories"] = list(classification.categories)

        return filt

    # ── 双路检索实现 ────────────────────────────────────────

    def _search_chroma(
        self,
        query: str,
        top_k: int,
        chroma_filter: dict,
    ) -> List[dict]:
        """Chroma 稠密检索，支持 source + category 过滤"""
        conditions = []
        if "source" in chroma_filter:
            conditions.append({"source": chroma_filter["source"]})
        if "categories" in chroma_filter and chroma_filter["categories"]:
            conditions.append({"category": {"$in": chroma_filter["categories"]}})

        # ChromaDB where 要求单操作符；多个条件用 $and 组合
        if len(conditions) == 0:
            chroma_where = None
        elif len(conditions) == 1:
            chroma_where = conditions[0]
        else:
            chroma_where = {"$and": conditions}

        results = self._chroma.search(
            query=query,
            top_k=top_k,
            filter_meta=chroma_where,
            source_weights=self._source_weights,
        )
        return results

    def _search_bm25(
        self,
        query: str,
        top_k: int,
        bm25_filter: dict,
    ) -> List[dict]:
        """BM25 关键词检索，支持 source + 多 category 合并"""
        categories = bm25_filter.get("categories", [])
        source = bm25_filter.get("source")

        if not categories:
            # 无 category 过滤：只用 source 查一次（原有行为）
            src_filter = {"source": source} if source else None
            raw = self._bm25.search(query, top_k=top_k, filter_meta=src_filter)
            return [
                {"id": doc_id, "text": self._bm25._docs.get(doc_id, ""), "score": score}  # noqa: SLF001
                for doc_id, score in raw
            ]

        # 多 category：每个 category 单独查，合并去重（保留最高分）
        all_results: Dict[str, Tuple[str, float]] = {}
        for cat in categories:
            cat_filter = {"category": cat}
            if source:
                cat_filter["source"] = source
            raw = self._bm25.search(query, top_k=top_k, filter_meta=cat_filter)
            for doc_id, score in raw:
                if doc_id not in all_results or score > all_results[doc_id][1]:
                    text = self._bm25._docs.get(doc_id, "")  # noqa: SLF001
                    all_results[doc_id] = (text, score)

        sorted_results = sorted(all_results.items(), key=lambda x: x[1][1], reverse=True)
        return [
            {"id": doc_id, "text": text, "score": score}
            for doc_id, (text, score) in sorted_results[:top_k]
        ]

    # ── 融合 ──────────────────────────────────────────────────

    def _rrf_fuse_multi(
        self,
        doc_lists: List[List[dict]],
        top_k: int = 3,
    ) -> List[dict]:
        """通用多路 RRF 融合。

        对每路文档列表分别按排名贡献 RRF 分数，合并排序。

        Args:
            doc_lists: 多路检索结果列表，每路为 [{"id":..., "text":..., "score":...}, ...]
            top_k: 返回数量

        Returns:
            融合后的 top-k 文档
        """
        scores: Dict[str, dict] = {}

        for doc_list in doc_lists:
            for rank, doc in enumerate(doc_list, start=1):
                doc_id = doc["id"]
                rrf = 1.0 / (RRF_K + rank)
                if doc_id in scores:
                    scores[doc_id]["rrf_score"] += rrf
                else:
                    scores[doc_id] = {"text": doc["text"], "rrf_score": rrf}

        ranked = sorted(scores.items(), key=lambda x: x[1]["rrf_score"], reverse=True)
        return [
            {"id": doc_id, "text": info["text"], "score": info["rrf_score"]}
            for doc_id, info in ranked[:top_k]
        ]

    def _rrf_fuse(
        self,
        dense_docs: List[dict],
        bm25_docs: List[dict],
        top_k: int = 3,
    ) -> List[dict]:
        """RRF (Reciprocal Rank Fusion) 融合两路排名。委托给 _rrf_fuse_multi。"""
        return self._rrf_fuse_multi([dense_docs, bm25_docs], top_k=top_k)
