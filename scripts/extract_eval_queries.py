"""从医患对话 JSON 中抽取来访者原话，作为 RAG 评估候选 query。

用法：
  python scripts/extract_eval_queries.py                     # 全量抽取，输出候选池
  python scripts/extract_eval_queries.py --sample 100        # 随机抽样 100 条
  python scripts/extract_eval_queries.py --dry-run           # 仅打印统计
"""

import json
import os
import re
import sys
import random
import argparse
from pathlib import Path
from typing import List, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_ROOTS = [
    r'C:\Users\xt\Desktop\Project\数据集处理\处理数据集1',
    r'C:\Users\xt\Desktop\Project\数据集处理\处理数据集2',
    r'C:\Users\xt\Desktop\Project\数据集处理\处理数据集3',
    r'C:\Users\xt\Desktop\Project\数据集处理\另一个班',
]

OUTPUT_PATH = PROJECT_ROOT / 'data' / 'eval' / 'candidate_queries.jsonl'


def _is_substantive(text: str, min_length: int = 10) -> bool:
    """判断文本是否有足够的实质性内容可以充当评估用 query。"""
    text = text.strip()
    if len(text) < min_length:
        return False
    # 纯标点/感叹词不算
    if re.fullmatch(r'[\s，。！？、；：""''…\.\!\?\-,;:\"\'“”（）()\d]+', text):
        return False
    # 至少包含一个中文汉字
    if not re.search(r'[\u4e00-\u9fff]', text):
        return False
    return True


def _read_conversation(folder: str) -> Optional[str]:
    """读取子文件夹中所有对话 JSON 的 human 发言，拼接成带 role 标记的文本（保留方向信息）。"""
    json_files = [f for f in os.listdir(folder) if f.endswith('.json')]
    if not json_files:
        return None

    lines = []
    for fname in sorted(json_files):
        fp = os.path.join(folder, fname)
        try:
            with open(fp, 'r', encoding='utf-8') as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue

        if not isinstance(data, list):
            continue

        for item in data:
            if not isinstance(item, dict) or 'conversations' not in item:
                continue
            for turn in item['conversations']:
                role = turn.get('from', '?')
                value = turn.get('value', '')
                lines.append(f"{role}: {value}")

    return '\n'.join(lines) if lines else None


def _extract_human_utterances(conversation_text: str) -> List[str]:
    """从拼接后的对话文本中提取所有 human 发言（去掉 role 前缀）。"""
    utterances = []
    for line in conversation_text.split('\n'):
        if line.startswith('human: '):
            text = line[len('human: '):].strip()
            if text:
                utterances.append(text)
    return utterances


def _find_conversation_folders(roots: List[str]) -> List[str]:
    """遍历数据目录，返回所有含 JSON 的子文件夹路径。"""
    folders = []
    seen = set()
    for root in roots:
        if not os.path.isdir(root):
            continue
        for r, _, fs in os.walk(root):
            if r in seen:
                continue
            if any(f.endswith('.json') for f in fs):
                seen.add(r)
                folders.append(r)
    folders.sort()
    return folders


def extract_queries(data_roots: List[str], min_length: int = 10) -> List[Dict]:
    """从对话文件夹中抽取所有来访者原话。

    Args:
        data_roots: 数据源根目录列表
        min_length: 最小 query 长度（字符）

    Returns:
        [{"query": "...", "source_folder": "..."}, ...]
    """
    folders = _find_conversation_folders(data_roots)
    results: List[Dict] = []
    seen_in_folder = {}  # folder_name → set of query texts for dedup
    global_seen = set()  # global dedup on exact match

    for folder in folders:
        folder_name = os.path.basename(folder)
        seen_in_folder.setdefault(folder_name, set())

        conv_text = _read_conversation(folder)
        if not conv_text:
            continue

        utterances = _extract_human_utterances(conv_text)
        for utt in utterances:
            if not _is_substantive(utt, min_length=min_length):
                continue
            # 同一文件夹内去重（完全相同）
            if utt in seen_in_folder[folder_name]:
                continue
            seen_in_folder[folder_name].add(utt)

            results.append({
                "query": utt,
                "source_folder": folder_name,
            })

    return results


def main():
    parser = argparse.ArgumentParser(description="抽取来访者原话作为 RAG 评估候选 query")
    parser.add_argument("--sample", type=int, default=0,
                        help="随机抽样 N 条（0=全部输出）")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅打印统计，不输出文件")
    args = parser.parse_args()

    print(f"=== 来访者 query 抽取 ===")
    print(f"数据源: {len(DATA_ROOTS)} 个目录\n")

    results = extract_queries(DATA_ROOTS, min_length=10)

    print(f"对话文件夹: {len(_find_conversation_folders(DATA_ROOTS))} 个")
    print(f"有效 query: {len(results)} 条 (≥10 字 + 去重)\n")

    if args.sample > 0 and len(results) > args.sample:
        random.seed(42)
        results = random.sample(results, args.sample)
        print(f"随机抽样: {args.sample} 条\n")

    if args.dry_run:
        print("--- dry-run: 不输出文件 ---")
        return

    # 输出 JSONL
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as fh:
        for item in results:
            fh.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"输出: {OUTPUT_PATH} ({len(results)} 条)")


if __name__ == '__main__':
    main()
