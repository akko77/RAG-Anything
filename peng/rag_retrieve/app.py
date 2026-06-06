#!/usr/bin/env python
"""
RAG Retrieve Web UI (Gradio)

提供查询检索、文档入库、索引管理三个功能 Tab。

用法:
    python peng/rag_retrieve/app.py
    浏览器打开终端输出的 URL
"""

import sys
import time
import logging
import shutil
from pathlib import Path

# 路径设置（与其他模块一致）
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE))

import gradio as gr
from elasticsearch import Elasticsearch

from config import ES_URL, ES_INDEX
from ingest import (
    get_es_client,
    ensure_index,
    ingest_file,
    delete_source_chunks,
)
from query import retrieve, format_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("app")


# ============================================================
# ES 连接（全局复用）
# ============================================================

_es = None


def get_es():
    global _es
    if _es is None:
        _es = get_es_client()
        _es.info()
    return _es


# ============================================================
# Tab 1: 查询检索
# ============================================================

def do_query(query, source_filter, top_k, top_n, index_name):
    """执行查询并返回格式化结果"""
    if not query or not query.strip():
        return "请输入查询内容。"

    try:
        es = get_es()
    except Exception as e:
        return f"无法连接 ES ({ES_URL}): {e}"

    source = (source_filter or "").strip() or None
    idx = (index_name or "").strip() or None

    t0 = time.time()
    try:
        results = retrieve(
            query=query.strip(),
            es=es,
            top_k=int(top_k),
            top_n=int(top_n),
            source_filter=source,
            show_rerank_diff=False,
            index=idx,
        )
    except Exception as e:
        return f"查询失败: {e}"
    elapsed = time.time() - t0

    output = format_results(results)
    output += f"\n\n---\n\n**耗时: {elapsed:.2f}s** | 候选 {int(top_k)} → 返回 {len(results)}"
    return output


# ============================================================
# Tab 2: 文档入库
# ============================================================

def do_ingest(files, reset, cached, index_name):
    """上传文件并入库"""
    if not files:
        return "请先上传文件。"

    try:
        es = get_es()
    except Exception as e:
        return f"无法连接 ES ({ES_URL}): {e}"

    idx = (index_name or "").strip() or None
    ensure_index(es, reset=False, index=idx)

    log_lines = []
    total = len(files)
    success = 0
    failed = 0

    for i, file_obj in enumerate(files, 1):
        src_path = Path(file_obj)
        file_name = src_path.name
        log_lines.append(f"\n[{i}/{total}] {file_name}")

        try:
            work_dir = _HERE / "uploads"
            work_dir.mkdir(exist_ok=True)
            dst_path = work_dir / file_name
            shutil.copy2(str(src_path), str(dst_path))

            ingest_file(str(dst_path), es, update=reset, cached=cached, index=idx)
            success += 1
            log_lines.append(f"  -> 完成")
        except Exception as e:
            failed += 1
            log_lines.append(f"  -> 失败: {e}")
            logger.error(f"入库失败 {file_name}: {e}")

    target_index = idx or ES_INDEX
    es.indices.refresh(index=target_index)
    count = es.count(index=target_index)["count"]
    log_lines.append(f"\n{'='*40}")
    log_lines.append(f"入库完成: 成功 {success}, 失败 {failed}")
    log_lines.append(f"索引 '{target_index}' 文档总数: {count}")

    return "\n".join(log_lines)


# ============================================================
# Tab 3: 索引管理
# ============================================================

def get_index_stats(index_name):
    """获取索引统计信息"""
    try:
        es = get_es()
    except Exception as e:
        return f"无法连接 ES ({ES_URL}): {e}"

    idx = (index_name or "").strip() or ES_INDEX

    try:
        if not es.indices.exists(index=idx):
            return f"索引 '{idx}' 不存在。"

        count = es.count(index=idx)["count"]

        agg_body = {
            "size": 0,
            "aggs": {
                "sources": {
                    "terms": {
                        "field": "metadata.source",
                        "size": 500,
                    }
                }
            },
        }
        resp = es.search(index=idx, body=agg_body)
        buckets = resp["aggregations"]["sources"]["buckets"]

        lines = [f"索引: {idx}", f"文档总数: {count}", ""]
        if buckets:
            lines.append("来源文件:")
            for b in buckets:
                source = Path(b["key"]).name
                cnt = b["doc_count"]
                lines.append(f"  {source} ({cnt} 条)")
        else:
            lines.append("（无来源文件）")

        return "\n".join(lines)
    except Exception as e:
        return f"获取统计失败: {e}"


def do_delete_source(source_name, index_name):
    """删除指定来源文件的数据"""
    if not source_name or not source_name.strip():
        return "请输入文件名。"

    try:
        es = get_es()
    except Exception as e:
        return f"无法连接 ES ({ES_URL}): {e}"

    idx = (index_name or "").strip() or None

    try:
        deleted = delete_source_chunks(es, source_name.strip(), index=idx)
        target_index = idx or ES_INDEX
        es.indices.refresh(index=target_index)
        return f"已删除 {deleted} 条文档 (来源: {source_name.strip()})"
    except Exception as e:
        return f"删除失败: {e}"


def do_clear_index(index_name):
    """清空整个索引"""
    try:
        es = get_es()
    except Exception as e:
        return f"无法连接 ES ({ES_URL}): {e}"

    idx = (index_name or "").strip() or ES_INDEX

    try:
        if es.indices.exists(index=idx):
            es.indices.delete(index=idx)
            return f"已删除索引 '{idx}'。重新入库时会自动创建。"
        else:
            return f"索引 '{idx}' 不存在，无需清空。"
    except Exception as e:
        return f"清空失败: {e}"


# ============================================================
# UI
# ============================================================

def create_app():
    with gr.Blocks(title="RAG Retrieve") as demo:
        gr.Markdown("# RAG Retrieve")

        # --- Tab 1: 查询检索 ---
        with gr.Tab("查询检索"):
            query_input = gr.Textbox(
                label="查询内容",
                placeholder="输入查询，例如：庄子说了什么？",
                lines=2,
            )
            with gr.Row():
                source_input = gr.Textbox(
                    label="来源过滤（可选，文件名）",
                    placeholder="例如：庄子.pdf",
                )
                top_k_input = gr.Slider(
                    minimum=5, maximum=100, value=10, step=5,
                    label="候选数 (top_k)",
                )
                top_n_input = gr.Slider(
                    minimum=1, maximum=20, value=5, step=1,
                    label="返回数 (top_n)",
                )
            with gr.Row():
                query_index_input = gr.Textbox(
                    label="索引名称",
                    placeholder=f"默认: {ES_INDEX}",
                )
            query_btn = gr.Button("查询", variant="primary")
            query_output = gr.Markdown(label="检索结果")

            query_btn.click(
                fn=do_query,
                inputs=[query_input, source_input, top_k_input, top_n_input, query_index_input],
                outputs=query_output,
            )
            query_input.submit(
                fn=do_query,
                inputs=[query_input, source_input, top_k_input, top_n_input, query_index_input],
                outputs=query_output,
            )

        # --- Tab 2: 文档入库 ---
        with gr.Tab("文档入库"):
            file_upload = gr.File(
                label="上传文件",
                file_count="multiple",
                file_types=[".pdf", ".txt", ".md", ".doc", ".docx", ".ppt", ".pptx",
                            ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".gif", ".webp"],
            )
            with gr.Row():
                reset_check = gr.Checkbox(label="覆盖已有数据（先删除再入库）", value=False)
                cached_check = gr.Checkbox(label="使用 MinerU 缓存（不重新解析）", value=False)
            with gr.Row():
                ingest_index_input = gr.Textbox(
                    label="索引名称",
                    placeholder=f"默认: {ES_INDEX}",
                )
            ingest_btn = gr.Button("开始入库", variant="primary")
            ingest_output = gr.Textbox(label="入库日志", lines=15)

            ingest_btn.click(
                fn=do_ingest,
                inputs=[file_upload, reset_check, cached_check, ingest_index_input],
                outputs=ingest_output,
            )

        # --- Tab 3: 索引管理 ---
        with gr.Tab("索引管理"):
            with gr.Row():
                mgmt_index_input = gr.Textbox(
                    label="索引名称",
                    placeholder=f"默认: {ES_INDEX}",
                )
            stats_btn = gr.Button("刷新统计")
            stats_output = gr.Textbox(label="索引统计", lines=15, value="点击「刷新统计」加载")
            stats_btn.click(fn=get_index_stats, inputs=mgmt_index_input, outputs=stats_output)

            gr.Markdown("### 删除指定文件")
            with gr.Row():
                del_source_input = gr.Textbox(label="文件名", placeholder="例如：庄子.pdf")
                del_btn = gr.Button("删除", variant="stop")
            del_output = gr.Textbox(label="操作结果", lines=3)
            del_btn.click(fn=do_delete_source, inputs=[del_source_input, mgmt_index_input], outputs=del_output)

            gr.Markdown("### 清空索引")
            clear_btn = gr.Button("清空整个索引", variant="stop")
            clear_output = gr.Textbox(label="操作结果", lines=3)
            clear_btn.click(fn=do_clear_index, inputs=mgmt_index_input, outputs=clear_output)

    return demo


if __name__ == "__main__":
    demo = create_app()
    demo.launch(server_name="0.0.0.0", server_port=7860)
