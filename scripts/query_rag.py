"""RAG 检索交互式调试工具

用法：
  python scripts/query_rag.py                    # 交互模式，逐条输入
  python scripts/query_rag.py "失眠怎么办"        # 单次查询
  python scripts/query_rag.py --verbose           # 显示完整文档内容
"""

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from modules.intervention.rag.retriever import KnowledgeRetriever


def print_result(idx: int, text: str, verbose: bool = False):
    preview = text if verbose else (text[:120] + "..." if len(text) > 120 else text)
    print(f"\n  [{idx}] {preview}")


def query_once(retriever: KnowledgeRetriever, query: str, top_k: int = 3, verbose: bool = False):
    print(f"\n查询: \"{query}\"")
    print("-" * 60)

    results = retriever.retrieve(query, top_k=top_k)

    if not results:
        print("  (未命中任何文档)")
        return

    for i, text in enumerate(results, 1):
        print_result(i, text, verbose=verbose)


def main():
    parser = argparse.ArgumentParser(description="RAG 检索交互式调试")
    parser.add_argument("query", nargs="?", help="查询文本（不传则进入交互模式）")
    parser.add_argument("-k", "--top-k", type=int, default=3, help="返回结果数（默认 3）")
    parser.add_argument("-v", "--verbose", action="store_true", help="显示完整文档内容")
    args = parser.parse_args()

    print("正在初始化 RAG 检索器...")
    retriever = KnowledgeRetriever()

    if args.query:
        query_once(retriever, args.query, top_k=args.top_k, verbose=args.verbose)
        return

    print("\n交互模式 — 输入查询文本，输入 quit 退出")
    print("=" * 60)

    while True:
        try:
            query = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            break

        query_once(retriever, query, top_k=args.top_k, verbose=args.verbose)


if __name__ == "__main__":
    main()
