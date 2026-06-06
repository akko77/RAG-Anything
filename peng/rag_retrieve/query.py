#!/usr/bin/env python
"""
RAG 检索：查询 → ES kNN 搜索 → rerank → 输出上下文

用法:
    python query.py                    # 交互式
    python query.py "庄子说了什么？"    # 单次查询
"""

import sys
import time
import asyncio
import logging
import argparse
import requests
from pathlib import Path

# 添加项目根目录和当前目录到 Python 路径
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent))  # 项目根目录（raganything）
sys.path.insert(0, str(_HERE))                 # 当前目录（config）

from elasticsearch import Elasticsearch

from config import (
    ES_URL, ES_INDEX, OLLAMA_URL, EMBEDDING_MODEL,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("query")


# ============================================================
# Embedding（复用 ingest 中的函数）
# ============================================================

def embed_query(text: str) -> list[float]:
    """调用 Ollama 获取单条文本的 embedding"""
    url = f"{OLLAMA_URL}/api/embed"
    payload = {"model": EMBEDDING_MODEL, "input": [text]}
    resp = requests.post(url, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["embeddings"][0]


# ============================================================
# ES kNN 搜索
# ============================================================

def knn_search(
    es: Elasticsearch,
    query_vector: list[float],
    top_k: int = 20,
    source_filter: str | None = None,
    index: str = None,
) -> list[dict]:
    """
    ES 8.x kNN 搜索，返回候选文档列表

    Args:
        source_filter: 过滤 metadata.source，支持精确匹配或文件名模糊匹配
        index: ES 索引名称，默认使用配置的 ES_INDEX
    """
    idx = index or ES_INDEX
    knn_body = {
        "field": "embedding",
        "query_vector": query_vector,
        "k": top_k,
        "num_candidates": top_k * 2,
    }

    # 添加 source 过滤
    if source_filter:
        knn_body["filter"] = {
            "bool": {
                "should": [
                    {"term": {"metadata.source": source_filter}},
                    {"wildcard": {"metadata.source": f"*{source_filter}*"}},
                ]
            }
        }

    body = {
        "knn": knn_body,
        "_source": ["content", "metadata"],
        "size": top_k,
    }
    t0 = time.time()
    resp = es.search(index=idx, body=body)
    logger.debug(f"[耗时] ES search API: {time.time() - t0:.3f}s")
    hits = resp["hits"]["hits"]

    results = []
    for hit in hits:
        results.append({
            "content": hit["_source"]["content"],
            "metadata": hit["_source"].get("metadata", {}),
            "es_score": hit["_score"],
        })
    return results


# ============================================================
# Rerank（复用 peng/rerank_server.py 的逻辑）
# ============================================================

def rerank(query: str, documents: list[str], top_n: int = 5) -> list[dict]:
    """
    使用 bge-reranker-v2-m3 对文档重排序。
    返回 [{"index": int, "relevance_score": float}, ...] 按分数降序。
    """
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from rerank_server import local_rerank

    loop = asyncio.new_event_loop()
    try:
        results = loop.run_until_complete(
            local_rerank(query=query, documents=documents, top_n=top_n)
        )
    finally:
        loop.close()
    return results


# ============================================================
# 查询主流程
# ============================================================

def retrieve(
    query: str,
    es: Elasticsearch,
    top_k: int = 20,
    top_n: int = 5,
    source_filter: str | None = None,
    show_rerank_diff: bool = True,
    index: str = None,
) -> list[dict]:
    """
    完整检索流程：query → embedding → ES kNN → rerank → 返回 top_n

    Args:
        source_filter: 过滤特定来源文件（文件名或路径）
        index: ES 索引名称，默认使用配置的 ES_INDEX

    Returns:
        [{"content", "metadata", "es_score", "rerank_score"}, ...]
    """
    t_total = time.time()
    logger.info(f"查询: {query}")
    if source_filter:
        logger.info(f"过滤来源: {source_filter}")

    # 1. Embedding
    t0 = time.time()
    query_vec = embed_query(query)
    t_embed = time.time() - t0
    logger.info(f"[耗时] Embedding: {t_embed:.3f}s (维度: {len(query_vec)})")

    # 2. ES kNN 检索
    t0 = time.time()
    candidates = knn_search(es, query_vec, top_k=top_k, source_filter=source_filter, index=index)
    t_knn = time.time() - t0
    logger.info(f"[耗时] ES kNN: {t_knn:.3f}s (返回 {len(candidates)} 条候选)")

    if not candidates:
        logger.info(f"[耗时] 总计: {time.time() - t_total:.3f}s")
        return []

    # 3. Rerank
    t0 = time.time()
    docs = [c["content"] for c in candidates]
    rerank_results = rerank(query, docs, top_n=top_n)
    t_rerank = time.time() - t0
    logger.info(f"[耗时] Rerank: {t_rerank:.3f}s (返回 top {len(rerank_results)})")

    # 4. 组装结果
    results = []
    for r in rerank_results:
        idx = r["index"]
        candidate = candidates[idx]
        candidate["rerank_score"] = r["relevance_score"]
        results.append(candidate)

    logger.info(f"[耗时] 总计: {time.time() - t_total:.3f}s (embedding={t_embed:.3f} knn={t_knn:.3f} rerank={t_rerank:.3f})")

    # 可选：显示 rerank 前后排序对比
    if show_rerank_diff and len(candidates) >= 3:
        logger.info("--- ES kNN top3 ---")
        for i, c in enumerate(candidates[:3]):
            preview = c["content"][:80].replace("\n", " ")
            logger.info(f"  [{i+1}] score={c['es_score']:.4f}  {preview}...")
        logger.info("--- Rerank top3 ---")
        for i, r in enumerate(results[:3]):
            preview = r["content"][:80].replace("\n", " ")
            logger.info(f"  [{i+1}] score={r['rerank_score']:.4f}  {preview}...")

    return results


def format_results(results: list[dict]) -> str:
    """格式化检索结果为 Markdown 文本"""
    if not results:
        return "未找到相关内容。"

    parts = []
    for i, r in enumerate(results, 1):
        meta = r["metadata"]
        source = Path(meta.get("source", "unknown")).name
        page_start = meta.get("page_start", "?")
        page_end = meta.get("page_end", "?")
        page_str = f"p{page_start}" if page_start == page_end else f"p{page_start}-{page_end}"
        score = r.get("rerank_score", 0)
        parts.append(
            f"### {i}. `{source}` {page_str}  |  score={score:.4f}\n\n"
            f"{r['content']}"
        )
    return "\n\n---\n\n".join(parts)


def interactive_mode(es: Elasticsearch, source_filter: str | None = None):
    """交互式查询"""
    print(f"RAG 检索引擎 (索引: {ES_INDEX})")
    if source_filter:
        print(f"过滤来源: {source_filter}")
    print("输入查询内容，输入 q 退出\n")

    while True:
        try:
            query = input("查询> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query or query.lower() in ("q", "quit", "exit"):
            break

        try:
            results = retrieve(query, es, source_filter=source_filter, show_rerank_diff=False)
            print(f"\n{format_results(results)}\n")
        except Exception as e:
            logger.error(f"查询失败: {e}")


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="RAG 检索查询")
    parser.add_argument("query", nargs="?", help="查询内容（不指定则进入交互模式）")
    parser.add_argument("--top-k", type=int, default=10, help="ES kNN 候选数")
    parser.add_argument("--top-n", type=int, default=5, help="最终返回结果数")
    parser.add_argument("--source", type=str, default=None, help="过滤来源文件（文件名或路径）")
    args = parser.parse_args()

    es = Elasticsearch(ES_URL)
    try:
        es.info()
    except Exception as e:
        logger.error(f"无法连接 ES ({ES_URL}): {e}")
        sys.exit(1)

    if args.query:
        results = retrieve(args.query, es, top_k=args.top_k, top_n=args.top_n, source_filter=args.source)
        print(f"\n{format_results(results)}")
    else:
        interactive_mode(es, source_filter=args.source)


if __name__ == "__main__":
    main()
