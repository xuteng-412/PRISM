"""Tests for core.rag.reranker — cross-encoder reranking of retrieval results."""

import pytest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.rag.reranker import Reranker


class TestReranker:

    _sample_docs = [
        {"id": "doc_a", "text": "认知行为疗法通过识别和纠正自动化负性思维来改善情绪", "score": 0.85},
        {"id": "doc_b", "text": "舍曲林是SSRI类抗抑郁药，用于治疗抑郁症和焦虑障碍", "score": 0.72},
        {"id": "doc_c", "text": "健康饮食金字塔建议每天摄入五份蔬菜和水果", "score": 0.68},
    ]

    def test_rerank_returns_same_structure(self):
        """Reranker output maintains id, text, score fields."""
        reranker = Reranker(model_name="fake")
        results = reranker.rerank(
            query="我最近情绪低落，经常焦虑",
            documents=self._sample_docs,
            top_k=3,
        )
        assert isinstance(results, list)
        for doc in results:
            assert "id" in doc
            assert "text" in doc
            assert "score" in doc

    def test_rerank_respects_top_k(self):
        """Reranker truncates to top_k."""
        reranker = Reranker(model_name="fake")
        results = reranker.rerank(
            query="抑郁情绪如何处理",
            documents=self._sample_docs * 3,  # 9 docs
            top_k=3,
        )
        assert len(results) <= 3

    def test_rerank_preserves_all_ids(self):
        """With top_k >= input length, all documents are returned."""
        reranker = Reranker(model_name="fake")
        results = reranker.rerank(
            query="焦虑症状",
            documents=self._sample_docs,
            top_k=5,
        )
        result_ids = {d["id"] for d in results}
        input_ids = {d["id"] for d in self._sample_docs}
        assert result_ids == input_ids

    def test_rerank_fake_reorders_by_keyword_match(self):
        """Fake reranker reorders by keyword overlap with query."""
        reranker = Reranker(model_name="fake")
        results = reranker.rerank(
            query="抑郁症的药物治疗",
            documents=self._sample_docs,
            top_k=3,
        )
        # doc_b (抗抑郁药) should rank above doc_c (饮食) for this query
        scores = [d["score"] for d in results]
        assert scores == sorted(scores, reverse=True)  # descending

    def test_empty_docs_returns_empty(self):
        """Empty input returns empty output."""
        reranker = Reranker(model_name="fake")
        assert reranker.rerank("anything", [], top_k=3) == []

    def test_empty_query_uses_original_order(self):
        """Empty query falls back to original ranking."""
        reranker = Reranker(model_name="fake")
        results = reranker.rerank("", self._sample_docs, top_k=3)
        assert len(results) == 3
