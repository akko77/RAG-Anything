#!/usr/bin/env python
"""
查询脚本：对已构建的庄子知识图谱进行查询

使用 test_d6_rag.py 构建的知识图谱存储目录 (rag_storage_zz)。
支持交互式查询、批量查询和 debug 模式。
"""

import os
import sys
import time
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
from lightrag import QueryParam
from lightrag.llm.openai import openai_embed
from lightrag.utils import EmbeddingFunc, logger
from raganything import RAGAnything, RAGAnythingConfig
from raganything.prompt_manager import set_prompt_language
from rerank_server import local_rerank


# ============================================================
# 配置（与 test_d6_rag.py 保持一致）
# ============================================================
MIMO_API_KEY = os.getenv("MIMO_API_KEY")
MIMO_BASE_URL = "https://token-plan-cn.xiaomimimo.com/v1"
MIMO_MODEL = "mimo-v2.5-pro"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BINDING_HOST", "http://localhost:11434/v1")
EMBEDDING_API_KEY = os.getenv("EMBEDDING_BINDING_API_KEY", "")

# 知识图谱存储目录（必须与构建时使用的目录一致）
WORKING_DIR = str(Path(__file__).parent / "rag_storage_zz")


# ============================================================
# LLM 函数 (MiMo API, OpenAI 兼容)
# ============================================================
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
# 计时查询：拆分各阶段耗时
# ============================================================
async def timed_query(rag: RAGAnything, query: str, mode: str = "hybrid",
                      conversation_history=None, history_turns: int = 10):
    """带计时的查询，拆分出各阶段耗时"""
    timings = {}

    # 阶段 1: 检索上下文（含关键词提取 + 向量搜索 + 图遍历 + rerank）
    t0 = time.time()
    context_param = QueryParam(
        mode=mode,
        only_need_context=True,
        conversation_history=conversation_history or [],
        history_turns=history_turns,
    )
    context = await rag.lightrag.aquery(query, param=context_param)
    t1 = time.time()
    timings["检索"] = t1 - t0
    context_len = len(context) if context else 0

    # 阶段 2: LLM 生成回答
    t2 = time.time()
    result = await rag.aquery(
        query,
        mode=mode,
        conversation_history=conversation_history or [],
        history_turns=history_turns,
    )
    t3 = time.time()
    timings["LLM生成"] = t3 - t2
    timings["总耗时"] = t3 - t0

    # 打印计时结果
    print(f"\n{'─' * 50}")
    print(f"AI: {result}")
    print(f"{'─' * 50}")
    print(f"⏱ 耗时统计:")
    for step, duration in timings.items():
        bar = "█" * int(duration / 0.5)  # 每 0.5 秒一个方块
        print(f"  {step:8s} {duration:6.2f}s {bar}")
    print(f"  {'上下文':8s} {context_len:6d} 字符")
    print(f"{'─' * 50}")

    return result


# ============================================================
# Debug 查询：输出检索到的上下文
# ============================================================
async def debug_query(rag: RAGAnything, query: str, mode: str = "hybrid"):
    """Debug 模式：只返回检索到的上下文，不调用 LLM 生成回答"""
    print(f"\n{'═' * 60}")
    print(f"[DEBUG] 查询: {query}")
    print(f"[DEBUG] 模式: {mode}")
    print(f"{'═' * 60}")

    # 使用 only_need_context=True 只获取上下文
    query_param = QueryParam(mode=mode, only_need_context=True)
    context = await rag.lightrag.aquery(query, param=query_param)

    print(f"\n{'─' * 60}")
    print("检索到的上下文:")
    print(f"{'─' * 60}")
    print(context)
    print(f"{'─' * 60}")
    print(f"上下文长度: {len(context)} 字符")
    print(f"{'═' * 60}")

    return context


async def debug_query_interactive(rag: RAGAnything, mode: str = "hybrid"):
    """交互式 debug 查询"""
    print("\n进入 Debug 查询模式（输入 'quit' 或 'exit' 退出）")
    print(f"查询模式: {mode}")
    print("将输出检索到的上下文，不调用 LLM 生成回答")
    print("─" * 50)

    while True:
        try:
            query = input("\n请输入问题: ").strip()
            if not query:
                continue
            if query.lower() in ("quit", "exit", "q"):
                print("退出查询。")
                break

            await debug_query(rag, query, mode=mode)

        except (KeyboardInterrupt, EOFError):
            print("\n退出查询。")
            break


# ============================================================
# 连续对话模式
# ============================================================
async def interactive_query(rag: RAGAnything, mode: str = "hybrid", history_turns: int = 10):
    """连续对话模式，支持上下文记忆"""
    conversation_history = []

    print("\n进入连续对话模式")
    print(f"查询模式: {mode} | 记忆轮数: {history_turns}")
    print("─" * 50)
    print("命令: quit/exit/q=退出 | clear=清空历史 | history=查看历史 | mode <名称>=切换模式")
    print("─" * 50)

    while True:
        try:
            query = input("\n你: ").strip()
            if not query:
                continue

            # 内置命令
            if query.lower() in ("quit", "exit", "q"):
                print("退出查询。")
                break
            if query.lower() == "clear":
                conversation_history.clear()
                print("已清空对话历史。")
                continue
            if query.lower() == "history":
                if not conversation_history:
                    print("（暂无对话历史）")
                else:
                    for i, turn in enumerate(conversation_history, 1):
                        role = "你" if turn["role"] == "user" else "AI"
                        content = turn["content"][:80] + ("..." if len(turn["content"]) > 80 else "")
                        print(f"  [{i}] {role}: {content}")
                continue
            if query.lower().startswith("mode "):
                new_mode = query.split(maxsplit=1)[1].strip()
                if new_mode in ("naive", "local", "global", "hybrid", "mix"):
                    mode = new_mode
                    print(f"已切换到 {mode} 模式")
                else:
                    print(f"无效模式，可选: naive, local, global, hybrid, mix")
                continue

            # 查询（带对话历史 + 计时）
            result = await timed_query(
                rag, query, mode=mode,
                conversation_history=conversation_history,
                history_turns=history_turns,
            )

            # 记录对话历史
            conversation_history.append({"role": "user", "content": query})
            conversation_history.append({"role": "assistant", "content": result})

        except (KeyboardInterrupt, EOFError):
            print("\n退出查询。")
            break


async def batch_query(rag: RAGAnything, queries: list, mode: str = "hybrid"):
    """批量查询模式"""
    print(f"\n批量查询（共 {len(queries)} 条，模式: {mode}）")
    print("=" * 60)

    for i, query in enumerate(queries, 1):
        print(f"\n[查询 {i}] {query}")
        result = await rag.aquery(query, mode=mode)
        print(f"[回答] {result}")
        print("─" * 50)


# ============================================================
# 主流程
# ============================================================
async def main():
    # 0. 设置中文提示词
    set_prompt_language("zh")

    # 1. 创建配置（与构建时一致，但不需要 parser 相关配置）
    config = RAGAnythingConfig(
        working_dir=WORKING_DIR,
        parser="mineru",
        parse_method="auto",
    )

    # 2. 构建 EmbeddingFunc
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

    # 3. 初始化 RAGAnything（加载已有知识图谱）
    rag = RAGAnything(
        config=config,
        llm_model_func=llm_model_func,
        embedding_func=emb_func,
        lightrag_kwargs={"rerank_model_func": local_rerank},
    )

    # 4. 初始化 LightRAG（加载已有知识图谱存储）
    logger.info("正在加载已有知识图谱...")
    result = await rag._ensure_lightrag_initialized()
    if not result.get("success"):
        print(f"错误: 加载知识图谱失败: {result.get('error')}")
        sys.exit(1)
    logger.info("知识图谱加载完成")

    # 5. 解析命令行参数
    args = sys.argv[1:]

    # 通用参数
    mode = "hybrid"
    history_turns = 10
    if "--mode" in args:
        idx = args.index("--mode")
        if idx + 1 < len(args):
            mode = args[idx + 1]
    if "--turns" in args:
        idx = args.index("--turns")
        if idx + 1 < len(args):
            history_turns = int(args[idx + 1])

    if "--debug" in args:
        # Debug 模式: query_zz.py --debug [--mode hybrid] ["问题"]
        query_args = [a for a in args if a not in ("--debug", "--mode", mode, "--turns", str(history_turns))]
        if query_args:
            await debug_query(rag, query_args[0], mode=mode)
        else:
            await debug_query_interactive(rag, mode=mode)

    elif "--batch" in args:
        batch_queries = [a for a in args if a not in ("--batch", "--mode", mode, "--turns", str(history_turns))]
        if not batch_queries:
            print("错误: --batch 模式需要至少一个问题参数")
            print("用法: python query_zz.py --batch \"问题1\" \"问题2\"")
            sys.exit(1)
        await batch_query(rag, batch_queries)

    else:
        # 默认连续对话模式
        await interactive_query(rag, mode=mode, history_turns=history_turns)

    # 6. 清理
    await rag.finalize_storages()


def run():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    if not MIMO_API_KEY:
        print("错误: 未找到 MIMO_API_KEY 环境变量，请在 .env 文件中配置")
        sys.exit(1)

    if not os.path.exists(WORKING_DIR):
        print(f"错误: 知识图谱存储目录不存在: {WORKING_DIR}")
        print("请先运行 test_d6_rag.py 构建知识图谱")
        sys.exit(1)

    print("=" * 50)
    print("庄子知识图谱查询")
    print("=" * 50)
    print(f"存储目录: {WORKING_DIR}")
    print()
    print("用法:")
    print("  连续对话:     python query_zz.py")
    print("  指定模式:     python query_zz.py --mode naive|local|global|hybrid")
    print("  指定记忆轮数: python query_zz.py --turns 20")
    print("  批量查询:     python query_zz.py --batch \"问题1\" \"问题2\"")
    print("  Debug模式:    python query_zz.py --debug \"问题\"")
    print("  Debug交互:    python query_zz.py --debug --mode hybrid")

    asyncio.run(main())


if __name__ == "__main__":
    run()
