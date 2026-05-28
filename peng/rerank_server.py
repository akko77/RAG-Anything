#!/usr/bin/env python
"""
本地 Rerank 服务：使用 transformers 加载 Qwen3-Reranker 模型

提供一个兼容 lightrag rerank 接口的异步函数，同时也提供 HTTP API。
启动后默认监听 http://localhost:8100/rerank

用法：
  python peng/rerank_server.py                    # 启动 HTTP 服务
  python peng/rerank_server.py --no-server        # 只测试，不启动服务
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
logger = logging.getLogger("rerank_server")

# ============================================================
# 配置
# ============================================================
RERANK_MODEL = os.getenv("RERANK_MODEL", "Qwen/Qwen3-Reranker-8B")
RERANK_DEVICE = os.getenv("RERANK_DEVICE", "auto")  # "auto", "cuda", "cpu"
RERANK_PORT = int(os.getenv("RERANK_PORT", "8100"))


# ============================================================
# 模型加载
# ============================================================
_model = None
_tokenizer = None


def load_model():
    """加载 reranker 模型（只加载一次）"""
    global _model, _tokenizer

    if _model is not None:
        return

    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    logger.info(f"正在加载 Reranker 模型: {RERANK_MODEL}")

    # 自动选择设备
    if RERANK_DEVICE == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = RERANK_DEVICE

    logger.info(f"使用设备: {device}")

    _tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL, trust_remote_code=True)
    _model = AutoModelForSequenceClassification.from_pretrained(
        RERANK_MODEL, trust_remote_code=True
    ).to(device)
    _model.eval()

    logger.info("Reranker 模型加载完成")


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
    本地 rerank 函数，兼容 lightrag 的 rerank_model_func 接口

    Args:
        query: 查询文本
        documents: 文档列表
        top_n: 返回前 N 个结果

    Returns:
        [{"index": int, "relevance_score": float}, ...]
    """
    import torch

    load_model()

    # 构造 query-document 对
    pairs = [[query, doc] for doc in documents]

    # 编码
    inputs = _tokenizer(
        pairs,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(_model.device)

    # 推理
    with torch.no_grad():
        outputs = _model(**inputs)
        # Qwen3-Reranker 输出 logits，取 softmax 作为相关性分数
        scores = torch.softmax(outputs.logits, dim=-1)[:, 1].tolist()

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
# HTTP 服务
# ============================================================
def create_app():
    """创建 FastAPI 应用"""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
    from typing import Optional

    app = FastAPI(title="Local Rerank Server")

    class RerankRequest(BaseModel):
        query: str
        documents: List[str]
        top_n: Optional[int] = None
        model: Optional[str] = None

    class RerankResult(BaseModel):
        index: int
        relevance_score: float

    class RerankResponse(BaseModel):
        results: List[RerankResult]

    @app.on_event("startup")
    async def startup():
        load_model()

    @app.post("/rerank", response_model=RerankResponse)
    async def rerank_endpoint(req: RerankRequest):
        try:
            results = await local_rerank(
                query=req.query,
                documents=req.documents,
                top_n=req.top_n,
            )
            return RerankResponse(results=results)
        except Exception as e:
            logger.error(f"Rerank error: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/health")
    async def health():
        return {"status": "ok", "model": RERANK_MODEL}

    return app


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
    logger.info("开始 rerank...")

    results = await local_rerank(query=query, documents=documents)

    print(f"\n{'─' * 50}")
    print("Rerank 结果:")
    print(f"{'─' * 50}")
    for r in results:
        print(f"  [{r['relevance_score']:.4f}] {documents[r['index']][:60]}...")
    print(f"{'─' * 50}")


# ============================================================
# 主入口
# ============================================================
def main():
    import argparse

    parser = argparse.ArgumentParser(description="本地 Rerank 服务")
    parser.add_argument("--port", type=int, default=RERANK_PORT, help="服务端口")
    parser.add_argument("--no-server", action="store_true", help="只测试，不启动服务")
    parser.add_argument("--test", action="store_true", help="启动前先测试")
    args = parser.parse_args()

    if args.no_server or args.test:
        asyncio.run(test_rerank())
        if args.no_server:
            return

    import uvicorn

    logger.info(f"启动 Rerank 服务，端口: {args.port}")
    logger.info(f"模型: {RERANK_MODEL}")
    logger.info(f"API: http://localhost:{args.port}/rerank")

    app = create_app()
    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
