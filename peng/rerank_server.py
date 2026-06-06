#!/usr/bin/env python
"""
本地 Rerank 函数：使用 FlagReranker 模型进行文档重排序

提供兼容 lightrag rerank_model_func 接口的异步函数。
使用 BAAI/bge-reranker-v2-m3 等 cross-encoder 模型，输出连续相关性分数。

用法：
  python peng/rerank_server.py --test       # 测试 rerank 功能
"""

import os
import sys
import asyncio
import logging
from pathlib import Path
from typing import List, Dict, Optional

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=False)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("rerank")

# ============================================================
# 配置
# ============================================================
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

# 延迟加载，避免 import 时就加载模型
_reranker = None


def _get_reranker():
    """懒加载 FlagReranker 实例"""
    global _reranker
    if _reranker is None:
        # .env 中的 HF_ENDPOINT 可能指向不可用的镜像站，清除后用 HuggingFace 官方源
        hf_endpoint = os.environ.get("HF_ENDPOINT", "")
        if hf_endpoint and "hf-mirror.com" in hf_endpoint:
            os.environ.pop("HF_ENDPOINT", None)
            logger.info("已清除不可用的 HF_ENDPOINT 镜像，使用 HuggingFace 官方源")

        import torch
        from FlagEmbedding import FlagReranker
        logger.info(f"加载 Reranker 模型: {RERANK_MODEL}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _reranker = FlagReranker(RERANK_MODEL, use_fp16=True)
        if device == "cuda":
            _reranker.model = _reranker.model.cuda()
        logger.info(f"Reranker 模型加载完成 (device={device})")
    return _reranker


# ============================================================
# Rerank 函数（兼容 lightrag 接口）
# ============================================================
async def local_rerank(
    query: str,
    documents: List[str],
    top_n: Optional[int] = None,
    **kwargs,
) -> List[Dict]:
    """
    使用 FlagReranker 进行文档重排序

    cross-encoder 对每个 (query, document) 对直接打分，
    输出连续的 relevance score，比 LLM yes/no 判断精准得多。

    Args:
        query: 查询文本
        documents: 文档列表
        top_n: 返回前 N 个结果

    Returns:
        [{"index": int, "relevance_score": float}, ...]
    """
    if not documents:
        return []

    reranker = _get_reranker()

    # 构造 query-document 对
    sentence_pairs = [[query, doc] for doc in documents]

    # FlagReranker.compute_score 是同步的，放到线程池避免阻塞事件循环
    scores = await asyncio.get_event_loop().run_in_executor(
        None, reranker.compute_score, sentence_pairs
    )

    # compute_score 返回单个 float 或 list[float]
    if isinstance(scores, (int, float)):
        scores = [float(scores)]
    else:
        scores = [float(s) for s in scores]

    # 构造结果
    results = [
        {"index": i, "relevance_score": score}
        for i, score in enumerate(scores)
    ]

    # 按分数降序排序
    results.sort(key=lambda x: x["relevance_score"], reverse=True)

    # 截取 top_n
    if top_n is not None:
        results = results[:top_n]

    return results


# ============================================================
# 测试
# ============================================================
async def test_rerank():
    """测试 rerank 功能"""
    query = "庄子中说的那个无用的树木叫什么名字？"
    documents = [
        "庄子说有一棵大树叫栎社树，因为无用而得以长寿。",
        "今天天气很好，适合出门散步。",
        "庄子·逍遥游中提到了大鹏展翅高飞的故事。",
        "栎社树是一棵被认为无用的大树，但庄子认为无用之用方为大用。",
        "孔子周游列国传播儒学思想。",
    ]

    logger.info(f"查询: {query}")
    logger.info(f"文档数: {len(documents)}")
    logger.info(f"模型: {RERANK_MODEL}")
    logger.info("开始 rerank...")

    results = await local_rerank(query=query, documents=documents)

    print(f"\n{'─' * 60}")
    print("Rerank 结果:")
    print(f"{'─' * 60}")
    for r in results:
        doc_preview = documents[r['index']][:50]
        print(f"  [{r['relevance_score']:.4f}] {doc_preview}...")
    print(f"{'─' * 60}")

    # 测试 top_n
    logger.info("测试 top_n=3...")
    top_results = await local_rerank(query=query, documents=documents, top_n=3)
    print(f"\ntop_n=3 结果:")
    for r in top_results:
        doc_preview = documents[r['index']][:50]
        print(f"  [{r['relevance_score']:.4f}] {doc_preview}...")


# ============================================================
# 主入口
# ============================================================
def main():
    import argparse

    parser = argparse.ArgumentParser(description="本地 Rerank 测试")
    parser.add_argument("--test", action="store_true", help="测试 rerank 功能")
    args = parser.parse_args()

    if args.test:
        asyncio.run(test_rerank())
    else:
        print("用法:")
        print("  python peng/rerank_server.py --test        # 测试 rerank")
        print()
        print("在 query_zz.py 中已自动集成，无需单独启动服务。")


if __name__ == "__main__":
    main()
