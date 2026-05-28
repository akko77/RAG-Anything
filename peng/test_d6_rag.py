#!/usr/bin/env python
"""
测试脚本：使用 RAGAnything 对 D6.0 版本发布说明 PDF 进行 RAG 处理和查询

基于 examples/raganything_example.py 的模式编写，使用 MiMo API 作为 LLM 后端。
"""

import os
import sys
import asyncio
import logging
from pathlib import Path
from functools import partial

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

# 加载项目根目录的 .env 文件
_project_root = Path(__file__).parent.parent
load_dotenv(dotenv_path=_project_root / ".env", override=False)

from openai import AsyncOpenAI
from lightrag.llm.openai import openai_embed
from lightrag.utils import EmbeddingFunc, logger
from raganything import RAGAnything, RAGAnythingConfig
from raganything.prompt_manager import set_prompt_language


# ============================================================
# 配置
# ============================================================
MIMO_API_KEY = os.getenv("MIMO_API_KEY")
MIMO_BASE_URL = "https://token-plan-cn.xiaomimimo.com/v1"
MIMO_MODEL = "mimo-v2.5-pro"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BINDING_HOST", "http://localhost:11434/v1")
EMBEDDING_API_KEY = os.getenv("EMBEDDING_BINDING_API_KEY", "")

# PDF 路径
PDF_PATH = str(Path(__file__).parent / "庄子_内篇.pdf")

# 输出和存储目录
OUTPUT_DIR = str(Path(__file__).parent / "output_zz_rag")
WORKING_DIR = str(Path(__file__).parent / "rag_storage_zz")


# ============================================================
# LLM 函数 (MiMo API, OpenAI 兼容)
# ============================================================
# OpenAI chat completions API 支持的参数白名单
_OPENAI_CHAT_PARAMS = {
    "temperature", "top_p", "max_tokens", "max_completion_tokens",
    "n", "stop", "presence_penalty", "frequency_penalty",
    "logit_bias", "user", "seed", "response_format", "tools",
    "tool_choice", "parallel_tool_calls", "stream",
}


async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
    """使用 MiMo API 进行文本生成"""
    client = AsyncOpenAI(api_key=MIMO_API_KEY, base_url=MIMO_BASE_URL)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})

    # 只保留 OpenAI API 支持的参数，过滤掉 LightRAG 内部参数
    clean_kwargs = {k: v for k, v in kwargs.items() if k in _OPENAI_CHAT_PARAMS}

    response = await client.chat.completions.create(
        model=MIMO_MODEL,
        messages=messages,
        max_tokens=4096,
        temperature=0.7,
        **clean_kwargs,
    )
    return response.choices[0].message.content


# ============================================================
# Embedding 函数 (使用 lightrag 内置的 openai_embed)
# ============================================================
# openai_embed 是 lightrag 提供的 OpenAI 兼容 embedding 函数，
# 支持 Ollama 等兼容 OpenAI API 的服务。


# ============================================================
# 主流程
# ============================================================
async def process_and_query():
    """处理 D6.0 发布说明 PDF 并执行查询"""

    logger.info("=" * 60)
    logger.info("开始处理庄子")
    logger.info(f"PDF 路径: {PDF_PATH}")
    logger.info("=" * 60)

    # 1. 创建 RAGAnything 配置
    config = RAGAnythingConfig(
        working_dir=WORKING_DIR,
        parser="mineru",
        parse_method="auto",
        enable_image_processing=True,
        enable_table_processing=True,
        enable_equation_processing=False,
    )

    # 2. 构建 EmbeddingFunc (使用 lightrag 内置的 openai_embed)
    #    max_token_size 设为 4096 以避免超出 nomic-embed-text 的上下文窗口
    emb_func = EmbeddingFunc(
        embedding_dim=EMBEDDING_DIM,
        max_token_size=4096,
        func=partial(
            openai_embed.func,
            model=EMBEDDING_MODEL,
            api_key=EMBEDDING_API_KEY or "ollama",
            base_url=EMBEDDING_BASE_URL,
        ),
    )

    # 3. 初始化 RAGAnything
    rag = RAGAnything(
        config=config,
        llm_model_func=llm_model_func,
        embedding_func=emb_func,
    )

    # 4. 设置中文提示词（知识图谱实体/关系提取用中文）
    set_prompt_language("zh")

    # 5. 处理文档
    logger.info("正在解析并插入文档到知识图谱...")
    await rag.process_document_complete(
        file_path=PDF_PATH,
        output_dir=OUTPUT_DIR,
        parse_method="auto",
    )
    logger.info("文档处理完成！")

    # 6. 执行查询
    queries = [
        # "D6.0 版本有哪些主要的新功能？",
        # "D6.0 版本修复了哪些已知问题？",
        # "D6.0 版本的系统要求是什么？",
        "庄子中说的那个无用的树木叫什么名字？"
    ]

    logger.info("\n" + "=" * 60)
    logger.info("开始查询")
    logger.info("=" * 60)

    for i, query in enumerate(queries, 1):
        logger.info(f"\n[查询 {i}] {query}")
        result = await rag.aquery(query, mode="hybrid")
        logger.info(f"[回答 {i}] {result}")
        print(f"\n{'─' * 40}")
        print(f"Q: {query}")
        print(f"A: {result}")

    # 7. 清理
    await rag.finalize_storages()
    logger.info("\n测试完成！")


def main():
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    if not MIMO_API_KEY:
        print("错误: 未找到 MIMO_API_KEY 环境变量，请在 .env 文件中配置")
        sys.exit(1)

    if not os.path.exists(PDF_PATH):
        print(f"错误: PDF 文件不存在: {PDF_PATH}")
        sys.exit(1)

    print("=" * 50)
    print("D6.0 版本发布说明 RAG 测试")
    print("=" * 50)

    asyncio.run(process_and_query())


if __name__ == "__main__":
    main()
