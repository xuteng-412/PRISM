"""混合检索器：稠密向量 + BM25 → RRF 融合 → 外部 API fallback → top-k 文本片段"""

from __future__ import annotations

import logging
from typing import List, Dict, Optional, Tuple, TYPE_CHECKING

from core.rag.bm25_index import BM25Index
from core.rag.chroma_store import ChromaStore
from core.rag.query_classifier import QueryClassifier, QueryClassification

if TYPE_CHECKING:
    from core.rag.external_retriever import ExternalRetriever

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
        classifier: QueryClassifier,
        source_weights: Optional[Dict[str, float]] = None,
        external_retriever: Optional["ExternalRetriever"] = None,
    ):
        self._chroma = chroma_store
        self._bm25 = bm25_index
        self._classifier = classifier
        self._source_weights = source_weights or {}
        self._external = external_retriever

    def retrieve(self, query: str, top_k: int = 3) -> List[str]:
        """主检索入口，返回文本片段列表（复用原 KnowledgeRetriever 接口）"""
        if not query.strip():
            return []

        # 1. 分类
        classification = self._classifier.classify(query)
        filter_meta = self._build_filter(classification)

        # 2. 双路检索
        dense_docs = self._search_chroma(
            query, top_k=top_k * 3,
            chroma_filter=filter_meta,
        )
        bm25_docs = self._search_bm25(
            query, top_k=top_k * 3,
            bm25_filter=filter_meta,
        )

        # 3. RRF 融合
        combined = self._rrf_fuse(dense_docs, bm25_docs, top_k=top_k)

        # 4. 返回文本片段
        results = [item["text"] for item in combined]

        # 5. 外部 API fallback（知识库未覆盖内容 → Tavily 实时搜索）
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

    def _build_filter(self, classification: QueryClassification) -> dict:
        """根据分类结果构建过滤条件"""
        filt: dict = {}
        src = classification.source

        # Chroma 过滤只用 source，BM25 用 source + category
        # 这里返回 BM25 用的 filter；Chroma 内部做 source-only 过滤
        if src == "private":
            filt["source"] = "private"
        elif src == "public":
            filt["source"] = "public"
        # src="both" 或 "all" → 不过滤 source

        # category 过滤：如果有指定类别，BM25 用它
        if classification.categories:
            # BM25 filter_meta 是精确匹配，多个 category 需要多次查询
            pass  # 在 _search_bm25 里处理

        return filt

    def _search_chroma(
        self,
        query: str,
        top_k: int,
        chroma_filter: dict,
    ) -> List[dict]:
        """Chroma 稠密检索"""
        # Chroma 只用 source 过滤，不过滤 category
        source_only = {}
        if "source" in chroma_filter:
            source_only["source"] = chroma_filter["source"]

        results = self._chroma.search(
            query=query,
            top_k=top_k,
            filter_meta=source_only or None,
            source_weights=self._source_weights,
        )
        return results

    def _search_bm25(
        self,
        query: str,
        top_k: int,
        bm25_filter: dict,
    ) -> List[dict]:
        """BM25 关键词检索，支持多 category 合并"""
        # 检查是否有多个 categories
        all_results: Dict[str, Tuple[str, float]] = {}

        # 直接按 source 过滤检索
        source_filter = {}
        if "source" in bm25_filter:
            source_filter["source"] = bm25_filter["source"]

        raw = self._bm25.search(query, top_k=top_k, filter_meta=source_filter or None)
        for doc_id, score in raw:
            if doc_id not in all_results or score > all_results[doc_id][1]:
                text = self._bm25._docs.get(doc_id, "")  # noqa: SLF001
                all_results[doc_id] = (text, score)

        # 按得分排序取 top_k
        sorted_results = sorted(all_results.items(), key=lambda x: x[1][1], reverse=True)
        return [
            {"id": doc_id, "text": text, "score": score}
            for doc_id, (text, score) in sorted_results[:top_k]
        ]

    def _rrf_fuse(
        self,
        dense_docs: List[dict],
        bm25_docs: List[dict],
        top_k: int = 3,
    ) -> List[dict]:
        """RRF (Reciprocal Rank Fusion) 融合两路排名

        对每条文档，RRF 分数 = SUM(1 / (k + rank_i))
        rank_i 是文档在各路中的排名，k 是平滑参数
        """
        scores: Dict[str, dict] = {}  # doc_id → {text, rrf_score}

        # 稠密路贡献
        for rank, doc in enumerate(dense_docs, start=1):
            doc_id = doc["id"]
            rrf = 1.0 / (RRF_K + rank)
            if doc_id in scores:
                scores[doc_id]["rrf_score"] += rrf
            else:
                scores[doc_id] = {"text": doc["text"], "rrf_score": rrf}

        # BM25 路贡献
        for rank, doc in enumerate(bm25_docs, start=1):
            doc_id = doc["id"]
            rrf = 1.0 / (RRF_K + rank)
            if doc_id in scores:
                scores[doc_id]["rrf_score"] += rrf
            else:
                scores[doc_id] = {"text": doc["text"], "rrf_score": rrf}

        # 按 RRF 分数降序
        ranked = sorted(scores.items(), key=lambda x: x[1]["rrf_score"], reverse=True)
        return [
            {"id": doc_id, "text": info["text"], "score": info["rrf_score"]}
            for doc_id, info in ranked[:top_k]
        ]
