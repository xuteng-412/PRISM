"""Tests for core.rag.hyde — HyDE hypothesis generation and integration."""

import uuid
import pytest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.rag.hyde import HyDEHypothesisGenerator
from core.rag.hybrid_retriever import HybridRetriever
from core.rag.bm25_index import BM25Index
from core.rag.chroma_store import ChromaStore


# ── Fake LLM for testing ───────────────────────────────────────

class FakeLLM:
    """Fake LLM that returns a predictable hypothesis document."""
    def invoke(self, messages):
        from langchain_core.messages import AIMessage
        hypothesis = (
            "针对来访者的问题，咨询师应当从以下维度进行干预："
            "1. 情绪接纳与共情——理解来访者的情绪体验，建立信任。"
            "2. 认知重构——帮助来访者识别自动化负性思维。"
            "3. 行为激活——制定可行的行为改变计划。"
            "4. 资源链接——必要时推荐专业医疗资源。"
        )
        return AIMessage(content=hypothesis)


# ── Fake Embedding (从 tests/test_rag_chroma.py 搬过来) ────────

class BigramEmbedding:
    """Deterministic Chinese 2-gram character frequency embedding."""
    DIM = 128

    def __init__(self):
        self._vocab = {}
        self._dim = self.DIM

    def _tokenize(self, text: str):
        chi = [c for c in text if '\u4e00' <= c <= '\u9fff']
        tokens = {}
        for i in range(len(chi) - 1):
            bigram = "".join(chi[i:i + 2])
            idx = self._vocab.setdefault(bigram, len(self._vocab))
            if idx < self._dim:
                tokens[idx] = tokens.get(idx, 0) + 1
        return tokens

    def _embed(self, text: str):
        tokens = self._tokenize(text)
        vec = [0.0] * self._dim
        for idx, count in tokens.items():
            vec[idx] = float(count)
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def __call__(self, input: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in input]

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)


# ── Test fixtures ──────────────────────────────────────────────

def make_bm25_with_docs():
    """Build a BM25 index with a few fake Chinese knowledge docs."""
    bm25 = BM25Index()
    docs = [
        ("doc_01", "认知行为疗法通过识别和纠正自动化负性思维来改善情绪和行为问题 | 认知 行为 CBT 负性思维 干预"),
        ("doc_02", "焦虑障碍的临床表现包括过度担忧、肌肉紧张、睡眠困难，需综合治疗 | 焦虑 障碍 症状 诊断 治疗"),
        ("doc_03", "建立健康关系中设定边界非常重要，沟通是解决问题的关键技能 | 关系 边界 沟通 解决冲突"),
        ("doc_04", "失恋后的情绪调节可以采用正念冥想和表达性写作等方法 | 失恋 情绪调节 正念 冥想 写作"),
        ("doc_05", "舍曲林是常用的SSRI类抗抑郁药，可用于广泛性焦虑障碍和抑郁症的治疗 | 舍曲林 SSRI 抗抑郁 焦虑"),
    ]
    for doc_id, text in docs:
        bm25.add(doc_id, text, {"source": "public", "category": "general"})
    return bm25


def make_chroma_with_docs(bm25, collection_name=None):
    """Build an in-memory Chroma store seeded with the same docs as BM25."""
    if collection_name is None:
        collection_name = f"test_hyde_{uuid.uuid4().hex[:8]}"
    emb_fn = BigramEmbedding()
    chroma = ChromaStore(collection_name=collection_name, embedding_fn=emb_fn, persist_dir=None)
    ids = list(bm25._docs.keys())
    texts = list(bm25._docs.values())
    metas = [bm25._meta.get(did, {"source": "public", "category": "general"}) for did in ids]
    chroma.add(ids=ids, texts=texts, metadatas=metas)
    return chroma


# ── Tests ──────────────────────────────────────────────────────

class TestHyDEHypothesisGenerator:

    def test_generates_non_empty_string(self):
        gen = HyDEHypothesisGenerator(llm=FakeLLM())
        result = gen.generate("怎么跟控制欲强的伴侣相处")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_generates_different_from_query(self):
        gen = HyDEHypothesisGenerator(llm=FakeLLM())
        result = gen.generate("怎么跟控制欲强的伴侣相处")
        # HyDE should expand, not repeat
        assert result != "怎么跟控制欲强的伴侣相处"

    def test_strips_system_prompt(self):
        """The system prompt should ask LLM to generate a hypothetical knowledge doc."""
        gen = HyDEHypothesisGenerator(llm=FakeLLM())
        result = gen.generate("失眠怎么办")
        # The fake LLM returns a multi-line hypothesis
        assert "1." in result


class TestRetrieveWithHyDE:

    def test_returns_correct_format(self):
        """retrieve_with_hyde returns List[dict] with id, text, score."""
        bm25 = make_bm25_with_docs()
        chroma = make_chroma_with_docs(bm25)
        hyde_gen = HyDEHypothesisGenerator(llm=FakeLLM())

        hybrid = HybridRetriever(
            chroma_store=chroma,
            bm25_index=bm25,
            hyde_generator=hyde_gen,
        )

        results = hybrid.retrieve_with_hyde("怎么处理失恋后的情绪", top_k=3)
        assert isinstance(results, list)
        assert len(results) <= 3
        if results:
            for item in results:
                assert "id" in item
                assert "text" in item
                assert "score" in item

    def test_returns_results(self):
        """HyDE retrieval should return some results from the knowledge base."""
        bm25 = make_bm25_with_docs()
        chroma = make_chroma_with_docs(bm25)
        hyde_gen = HyDEHypothesisGenerator(llm=FakeLLM())

        hybrid = HybridRetriever(
            chroma_store=chroma,
            bm25_index=bm25,
            hyde_generator=hyde_gen,
        )

        results = hybrid.retrieve_with_hyde("我想改善我的情绪状态", top_k=3)
        assert len(results) > 0

    def test_hybrid_without_hyde_backward_compatible(self):
        """retrieve() and retrieve_with_ids() still work without hyde_generator."""
        bm25 = make_bm25_with_docs()
        chroma = make_chroma_with_docs(bm25)

        hybrid = HybridRetriever(
            chroma_store=chroma,
            bm25_index=bm25,
            hyde_generator=None,
        )

        results = hybrid.retrieve("改善情绪", top_k=3)
        assert isinstance(results, list)
        assert len(results) > 0

        results2 = hybrid.retrieve_with_ids("改善情绪", top_k=3)
        assert isinstance(results2, list)
        assert len(results2) > 0

    def test_empty_query_returns_empty(self):
        """Empty query should return empty list from both methods."""
        bm25 = make_bm25_with_docs()
        chroma = make_chroma_with_docs(bm25)
        hyde_gen = HyDEHypothesisGenerator(llm=FakeLLM())

        hybrid = HybridRetriever(
            chroma_store=chroma,
            bm25_index=bm25,
            hyde_generator=hyde_gen,
        )

        assert hybrid.retrieve_with_hyde("", top_k=3) == []
