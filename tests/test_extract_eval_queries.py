"""Tests for extract_eval_queries.py — conversation query extraction."""

import json
import os
import shutil
import tempfile
from pathlib import Path

import pytest

# Import the module under test
_SCRIPT_DIR = Path(__file__).resolve().parent.parent / "scripts"
import sys
sys.path.insert(0, str(_SCRIPT_DIR))

from extract_eval_queries import extract_queries, _is_substantive


def make_conversation(human_utterances, assistant_utterances=None):
    """Build a single conversation JSON with alternating turns."""
    assistant_utterances = assistant_utterances or ["好的，我理解了。"] * len(human_utterances)
    turns = []
    for h, a in zip(human_utterances, assistant_utterances):
        turns.append({"from": "human", "value": h})
        turns.append({"from": "assistant", "value": a})
    return [{"conversations": turns}]


def make_conv_folder(base_dir, folder_name, conversations):
    """Create a conversation folder with JSON files."""
    folder = base_dir / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    for i, conv in enumerate(conversations):
        fp = folder / f"conv_{i}.json"
        fp.write_text(json.dumps(conv, ensure_ascii=False), encoding="utf-8")
    return folder


class TestIsSubstantive:
    def test_too_short(self):
        assert not _is_substantive("对")
        assert not _is_substantive("好")

    def test_short_but_valid(self):
        assert _is_substantive("我开始回学校了", min_length=6)
        assert _is_substantive("不知道该怎么办", min_length=6)

    def test_pure_exclamation(self):
        assert not _is_substantive("啊")
        assert not _is_substantive("嗯嗯")


class TestExtractQueries:
    def setup_method(self):
        self.tmp = Path(tempfile.mkdtemp())

    def teardown_method(self):
        if self.tmp.exists():
            shutil.rmtree(self.tmp)

    def test_extracts_human_utterances(self):
        """Human utterances are extracted; assistant utterances are not."""
        conv = make_conversation(
            human_utterances=["我最近睡不好，总是半夜醒来"],
            assistant_utterances=["让我了解一下你的作息时间"],
        )
        make_conv_folder(self.tmp, "case_01", [conv])
        results = extract_queries([str(self.tmp)], min_length=10)
        queries = [r["query"] for r in results]
        assert "我最近睡不好，总是半夜醒来" in queries
        assert "让我了解一下你的作息时间" not in queries

    def test_filters_short_utterances(self):
        """Utterances shorter than min_length are excluded."""
        conv = make_conversation(
            human_utterances=["对", "高二了", "我觉得他从来不听我说话，每次我表达感受都会被忽略"],
        )
        make_conv_folder(self.tmp, "case_02", [conv])
        results = extract_queries([str(self.tmp)], min_length=10)
        queries = [r["query"] for r in results]
        assert "对" not in queries
        assert "高二了" not in queries
        assert "我觉得他从来不听我说话，每次我表达感受都会被忽略" in queries

    def test_records_source_folder(self):
        """Each result carries its source folder name."""
        conv = make_conversation(
            human_utterances=["我每天都很焦虑，做什么事情都无法集中注意力"],
        )
        make_conv_folder(self.tmp, "cjh13_09月13日", [conv])
        results = extract_queries([str(self.tmp)], min_length=10)
        assert results[0]["source_folder"] == "cjh13_09月13日"

    def test_deduplicates_similar_queries(self):
        """Near-identical utterances from the same conversation are deduplicated."""
        conv = make_conversation(
            human_utterances=[
                "我吃了舍曲林两周还是头晕",
                "我吃了舍曲林两周还是头晕",
                "我吃了舒乐安定两周还是头晕",  # different drug, should be kept
            ],
        )
        make_conv_folder(self.tmp, "case_03", [conv])
        results = extract_queries([str(self.tmp)], min_length=10)
        queries = [r["query"] for r in results]
        assert len(queries) == 2
        assert "我吃了舍曲林两周还是头晕" in queries
        assert "我吃了舒乐安定两周还是头晕" in queries

    def test_multiple_folders(self):
        """Queries from multiple conversation folders are all collected."""
        conv1 = make_conversation(human_utterances=["我最近情绪波动特别大，有时候控制不住"])
        conv2 = make_conversation(human_utterances=["分手之后我一直走不出来，总是失眠"])
        make_conv_folder(self.tmp, "folder_a", [conv1])
        make_conv_folder(self.tmp, "folder_b", [conv2])
        results = extract_queries([str(self.tmp)], min_length=10)
        assert len(results) >= 2  # at least one from each folder

    def test_skips_empty_folders(self):
        """Folders without valid conversations are gracefully skipped."""
        empty_folder = self.tmp / "empty_case"
        empty_folder.mkdir()
        results = extract_queries([str(self.tmp)], min_length=10)
        assert isinstance(results, list)
