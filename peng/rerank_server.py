#!/usr/bin/env python
"""
本地 Rerank 函数：通过 Ollama API 调用 Qwen3-Reranker 模型

提供兼容 lightrag rerank_model_func 接口的异步函数。
直接使用 Ollama 已加载的模型，无需额外下载。

用法：
  python peng/rerank_server.py --test       # 测试 rerank 功能
  python peng/rerank_server.py --test-quick  # 快速测试（不加载模型）
"""

import os
import sys
import json
import asyncio
import logging
import aiohttp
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
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
RERANK_MODEL = os.getenv("RERANK_MODEL", "dengcao/Qwen3-Reranker-8B:Q4_K_M")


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
    本地 rerank 函数，通过 Ollama API 调用 Qwen3-Reranker

    对每个 query-document 对，让模型判断相关性（输出 yes/no），
    取 "yes" 的概率作为相关性分数。

    Args:
        query: 查询文本
        documents: 文档列表
        top_n: 返回前 N 个结果

    Returns:
        [{"index": int, "relevance_score": float}, ...]
    """
    if not documents:
        return []

    async with aiohttp.ClientSession() as session:
        # 并发请求所有文档的相关性判断
        tasks = [
            _score_single(session, query, doc)
            for doc in documents
        ]
        scores = await asyncio.gather(*tasks)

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


async def _score_single(
    session: aiohttp.ClientSession,
    query: str,
    document: str,
) -> float:
    """对单个 query-document 对进行相关性评分"""

    prompt = (
        f"Query: {query}\n"
        f"Document: {document}\n\n"
        f"Is this document relevant to the query? "
        f"Answer with only \"yes\" or \"no\"."
    )

    payload = {
        "model": RERANK_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 3,
        },
    }

    try:
        async with session.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            if resp.status != 200:
                logger.warning(f"Ollama API error: {resp.status}")
                return 0.0

            data = await resp.json()
            response_text = data.get("response", "").strip().lower()

            # 解析回答
            if "yes" in response_text:
                return 1.0
            elif "no" in response_text:
                return 0.0
            else:
                # 如果回答不是 yes/no，尝试从 context 中推断
                # Qwen3-Reranker 的 context 包含 token ids
                # 可以通过 "yes"/"no" token 的概率来判断
                logger.debug(f"Unexpected rerank response: {response_text}")
                return 0.5

    except Exception as e:
        logger.warning(f"Rerank scoring error: {e}")
        return 0.0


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
        print(f"  [{r['relevance_score']:.2f}] {doc_preview}...")
    print(f"{'─' * 60}")

    # 测试 top_n
    logger.info("测试 top_n=3...")
    top_results = await local_rerank(query=query, documents=documents, top_n=3)
    print(f"\ntop_n=3 结果:")
    for r in top_results:
        doc_preview = documents[r['index']][:50]
        print(f"  [{r['relevance_score']:.2f}] {doc_preview}...")


async def test_ollama_connection():
    """测试 Ollama 连接"""
    async with aiohttp.ClientSession() as session:
        try:
            async with session.get(
                f"{OLLAMA_BASE_URL}/api/tags",
                timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    models = [m["name"] for m in data.get("models", [])]
                    logger.info(f"Ollama 连接成功，已加载模型: {models}")

                    # 检查 rerank 模型是否存在
                    rerank_found = any(RERANK_MODEL in m for m in models)
                    if rerank_found:
                        logger.info(f"Rerank 模型已找到: {RERANK_MODEL}")
                    else:
                        logger.warning(f"Rerank 模型未找到: {RERANK_MODEL}")
                        logger.warning(f"可用模型: {models}")
                    return rerank_found
                else:
                    logger.error(f"Ollama API error: {resp.status}")
                    return False
        except Exception as e:
            logger.error(f"Ollama 连接失败: {e}")
            return False


# ============================================================
# 主入口
# ============================================================
def main():
    import argparse

    parser = argparse.ArgumentParser(description="本地 Rerank 测试")
    parser.add_argument("--test", action="store_true", help="测试 rerank 功能")
    parser.add_argument("--test-quick", action="store_true", help="快速测试 Ollama 连接")
    args = parser.parse_args()

    if args.test_quick:
        asyncio.run(test_ollama_connection())
    elif args.test:
        asyncio.run(test_rerank())
    else:
        print("用法:")
        print("  python peng/rerank_server.py --test        # 测试 rerank")
        print("  python peng/rerank_server.py --test-quick  # 测试连接")
        print()
        print("在 query_zz.py 中已自动集成，无需单独启动服务。")


if __name__ == "__main__":
    main()
