#!/usr/bin/env python
"""
RAG Retrieve Web UI (Gradio)

提供查询检索、文档入库、索引管理三个功能 Tab。

用法:
    python peng/rag_retrieve/app.py
    浏览器打开终端输出的 URL
"""

import sys
import re
import time
import json
import logging
import shutil
import subprocess
import threading
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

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
from query import retrieve

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("app")

# SumatraPDF 路径
SUMATRA_PATH = r"C:\software\PDF阅读器\SumatraPDF\SumatraPDF.exe"

# MinerU/LibreOffice 输出目录
_MINERU_OUTPUT = _HERE.parent / "mineru_output"
_LIBREOFFICE_OUTPUT = _HERE.parent / "libreoffice_output"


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
# 文件定位：源文件 → MinerU 转换后的 PDF
# ============================================================

def find_pdf_for_source(source: str) -> str | None:
    src = Path(source)
    stem = src.stem

    if src.suffix.lower() == ".pdf" and src.exists():
        return str(src)

    candidates = list(_MINERU_OUTPUT.glob(f"{stem}/**/*_layout.pdf"))
    if candidates:
        return str(candidates[0])

    candidates = list(_LIBREOFFICE_OUTPUT.glob(f"mineru_output/{stem}/**/*_layout.pdf"))
    if candidates:
        return str(candidates[0])

    lo_pdf = _LIBREOFFICE_OUTPUT / f"{stem}.pdf"
    if lo_pdf.exists():
        return str(lo_pdf)

    if src.exists():
        return str(src)
    return None


def open_file_with_sumatra(pdf_path: str, page: int = None):
    cmd = [SUMATRA_PATH]
    if page and isinstance(page, int) and page > 0:
        cmd.extend(["-page", str(page)])
    cmd.append(pdf_path)
    subprocess.Popen(cmd)


# ============================================================
# 保存最近一次查询结果
# ============================================================

_last_results = []


# ============================================================
# Tab 1: 查询检索
# ============================================================

def highlight_keywords(text: str, query: str) -> str:
    """对文本中的查询关键词进行 HTML 高亮"""
    # 提取中文词（连续中文字符，长度>=2）和英文词（长度>=2）
    keywords = []
    # 中文词：连续中文，2字以上
    keywords += re.findall(r'[\u4e00-\u9fff]{2,}', query)
    # 英文词：2字母以上
    keywords += re.findall(r'[a-zA-Z]{2,}', query)
    # 去重、按长度降序（长词优先匹配）
    keywords = sorted(set(keywords), key=len, reverse=True)

    if not keywords:
        return text

    # 转义 HTML
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    # 逐个关键词高亮（不区分大小写）
    for kw in keywords:
        pattern = re.compile(re.escape(kw), re.IGNORECASE)
        text = pattern.sub(lambda m: f'<mark class="kw-hl">{m.group()}</mark>', text)

    return text


def format_results_html(results: list[dict], query: str = "") -> str:
    if not results:
        return "<p>未找到相关内容。</p>"

    parts = []
    for i, r in enumerate(results):
        meta = r["metadata"]
        source = meta.get("source", "unknown")
        file_name = Path(source).name
        page_start = meta.get("page_start", "?")
        page_end = meta.get("page_end", "?")
        page_str = f"p{page_start}" if page_start == page_end else f"p{page_start}-{page_end}"
        score = r.get("rerank_score", 0)

        content = r["content"]
        if query:
            preview = highlight_keywords(content, query)
        else:
            preview = content.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        preview = preview.replace("\n", "<br>")

        parts.append(f'''
        <div class="result-card" data-idx="{i}">
          <div class="result-header">
            <span class="result-num">{i + 1}</span>
            <a href="#" class="result-link" data-idx="{i}">📄 {file_name}</a>
            <span class="result-meta">{page_str} | score={score:.4f}</span>
          </div>
          <div class="result-body">{preview}</div>
        </div>''')

    return "\n".join(parts)


def do_query(query, source_filter, top_k, top_n, index_name):
    global _last_results

    if not query or not query.strip():
        _last_results = []
        return "<p>请输入查询内容。</p>"

    try:
        es = get_es()
    except Exception as e:
        _last_results = []
        return f"<p>无法连接 ES ({ES_URL}): {e}</p>"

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
        _last_results = []
        return f"<p>查询失败: {e}</p>"
    elapsed = time.time() - t0

    _last_results = results

    html = format_results_html(results, query=query.strip())
    html += f'''
    <div class="result-footer">
      耗时: {elapsed:.2f}s | 候选 {int(top_k)} → 返回 {len(results)} |
      点击文件名用 SumatraPDF 打开
    </div>'''
    return html


def do_open_by_idx(idx_str):
    if not _last_results:
        return "请先执行查询。"

    try:
        idx = int(idx_str)
    except (ValueError, TypeError):
        return "无效序号。"

    if idx < 0 or idx >= len(_last_results):
        return f"序号超出范围（0-{len(_last_results)-1}）。"

    r = _last_results[idx]
    meta = r.get("metadata", {})
    source = meta.get("source", "")
    page = meta.get("page_start")

    pdf_path = find_pdf_for_source(source)
    if not pdf_path:
        return f"找不到文件: {Path(source).name}"

    try:
        open_file_with_sumatra(pdf_path, page)
        page_str = f" 第{page}页" if page and isinstance(page, int) else ""
        return f"已打开: {Path(pdf_path).name}{page_str}"
    except Exception as e:
        return f"打开失败: {e}"


# ============================================================
# Tab 2: 文档入库
# ============================================================

def do_ingest(files, reset, cached, index_name):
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

RESULT_CSS = """
.result-card {
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 12px;
    background: #fafafa;
}
.result-card:hover {
    border-color: #90caf9;
    background: #f0f7ff;
}
.result-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
}
.result-num {
    background: #1976d2;
    color: white;
    border-radius: 50%;
    width: 26px;
    height: 26px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 13px;
    font-weight: bold;
    flex-shrink: 0;
}
.result-link {
    color: #1565c0;
    font-weight: 600;
    text-decoration: none;
    font-size: 15px;
    cursor: pointer;
}
.result-link:hover {
    text-decoration: underline;
    color: #0d47a1;
}
.result-meta {
    color: #666;
    font-size: 13px;
    margin-left: auto;
}
.result-body {
    color: #333;
    font-size: 13px;
    line-height: 1.6;
}
.kw-hl {
    background: #fff3cd;
    color: #856404;
    padding: 1px 3px;
    border-radius: 3px;
    font-weight: 600;
}
.result-footer {
    color: #888;
    font-size: 13px;
    padding: 8px 0;
}
/* 隐藏 open_idx 输入框 */
#open_idx_input {
    display: none !important;
}
"""

CLICK_JS = """
<script>
// Gradio 6.x API: POST 获取 event_id，再 GET 读取 SSE 结果
function openFileViaAPI(idx) {
    var num = String(parseInt(idx));
    var apiBase = window.location.origin;

    fetch(apiBase + '/gradio_api/call/do_open_by_idx', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ data: [num] })
    })
    .then(function(resp) {
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        return resp.json();
    })
    .then(function(info) {
        // Gradio 6.x 返回 { event_id: "..." }
        var eventId = info.event_id;
        if (!eventId) throw new Error('No event_id');
        return fetch(apiBase + '/gradio_api/call/do_open_by_idx/' + eventId);
    })
    .then(function(resp) {
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        return resp.text();
    })
    .then(function(sseText) {
        // SSE 格式: "event: complete\\ndata: [...]\\n\\n"
        // 提取 data 行中的 JSON
        var match = sseText.match(/^data:\\s*(.+)$/m);
        if (match) {
            var data = JSON.parse(match[1]);
            var msg = (Array.isArray(data) && data.length > 0) ? data[0] : String(data);
            // 更新打开状态
            var statusBox = findStatusBox();
            if (statusBox) setNativeValue(statusBox, msg);
        }
    })
    .catch(function(err) {
        console.error('Open file failed:', err);
        var statusBox = findStatusBox();
        if (statusBox) setNativeValue(statusBox, '打开失败: ' + err.message);
    });
}

function setNativeValue(el, val) {
    var proto = el.tagName === 'TEXTAREA'
        ? window.HTMLTextAreaElement.prototype
        : window.HTMLInputElement.prototype;
    var setter = Object.getOwnPropertyDescriptor(proto, 'value');
    if (setter && setter.set) {
        setter.set.call(el, val);
    } else {
        el.value = val;
    }
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
}

function findStatusBox() {
    // 找最近一次查询结果下方的"打开状态" textbox
    // Gradio 6.x 中 label 文本在 <span> 中
    var allLabels = document.querySelectorAll('label span, label');
    for (var i = 0; i < allLabels.length; i++) {
        if (allLabels[i].textContent.trim() === '打开状态') {
            // 找到 label 后，在其父级容器中找 textarea
            var container = allLabels[i].closest('.gradio-container, .gr-block, [class*="textbox"]');
            if (!container) container = allLabels[i].parentElement.parentElement;
            var ta = container ? container.querySelector('textarea') : null;
            if (ta) return ta;
        }
    }
    // 兜底：遍历所有 textarea
    var all = document.querySelectorAll('textarea');
    for (var i = 0; i < all.length; i++) {
        var p = all[i].parentElement;
        for (var d = 0; d < 8 && p; d++) {
            if (p.querySelector && p.querySelector('label') &&
                p.querySelector('label').textContent.indexOf('打开状态') >= 0) return all[i];
            p = p.parentElement;
        }
    }
    return null;
}

function attachResultLinks() {
    document.querySelectorAll('.result-link').forEach(function(link) {
        if (link._bound) return;
        link._bound = true;
        link.addEventListener('click', function(e) {
            e.preventDefault();
            e.stopPropagation();
            var idx = this.getAttribute('data-idx');
            openFileViaAPI(idx);
        });
    });
}

var observer = new MutationObserver(function() {
    attachResultLinks();
});
observer.observe(document.body, { childList: true, subtree: true });
setTimeout(attachResultLinks, 500);
</script>
"""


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
            query_output = gr.HTML(label="检索结果")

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

            # 隐藏的输入框，供 JS fallback 使用
            open_idx_input = gr.Textbox(
                label="open_idx",
                placeholder="open_idx",
                value="",
                elem_id="open_idx_input",
                visible=False,
            )
            open_status = gr.Textbox(label="打开状态", lines=1)

            open_idx_input.change(
                fn=do_open_by_idx,
                inputs=open_idx_input,
                outputs=open_status,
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
    demo.launch(server_name="0.0.0.0", server_port=7860, css=RESULT_CSS, head=CLICK_JS)
