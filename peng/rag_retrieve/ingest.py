#!/usr/bin/env python
"""
文档摄入：解析 → 切片 → embedding → 写入 Elasticsearch

用法:
    python ingest.py <文件或目录> [--reset]
    python ingest.py peng/庄子.pdf
    python ingest.py peng/ --reset   # 清空索引后重新入库
"""

import sys
import hashlib
import logging
import argparse
import requests
from pathlib import Path

# 添加项目根目录和当前目录到 Python 路径
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent))  # 项目根目录（raganything）
sys.path.insert(0, str(_HERE))                 # 当前目录（config）

import tiktoken
from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk

from config import (
    ES_URL, ES_INDEX, OLLAMA_URL, EMBEDDING_MODEL,
    CHUNK_SIZE, CHUNK_OVERLAP, INDEX_MAPPING,
    VISION_MODEL, ENABLE_IMAGE_PROCESSING,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("ingest")


# ============================================================
# 多模态处理（复用 RAGAnything 的 prompt 模板）
# ============================================================

def describe_image(image_path: str, caption: list = None) -> str:
    """
    调用 Ollama 多模态 LLM 生成图片描述。
    使用 RAGAnything 的 vision_prompt 模板。

    Args:
        image_path: 图片文件路径
        caption: 图片标题列表

    Returns:
        图片描述文本
    """
    if not ENABLE_IMAGE_PROCESSING:
        return ""

    import base64
    from raganything.prompts_zh import PROMPTS_ZH as PROMPTS

    # 编码图片
    try:
        with open(image_path, "rb") as f:
            image_base64 = base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        logger.error(f"图片编码失败 {image_path}: {e}")
        return ""

    # 使用 RAGAnything 的 prompt 模板
    vision_prompt = PROMPTS["vision_prompt"].format(
        entity_name="descriptive name for this image",
        image_path=image_path,
        captions=", ".join(caption) if caption else "None",
        footnotes="None",
    )

    system_prompt = PROMPTS["IMAGE_ANALYSIS_SYSTEM"]

    try:
        url = f"{OLLAMA_URL}/api/generate"
        payload = {
            "model": VISION_MODEL,
            "prompt": vision_prompt,
            "images": [image_base64],
            "stream": False,
            "system": system_prompt,
        }
        logger.debug(f"调用 Ollama API: {url}, model={VISION_MODEL}, image_size={len(image_base64)}")
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        result = resp.json()
        response_text = result.get("response", "").strip()

        # 尝试解析 JSON 响应
        import json
        try:
            # 提取 JSON 部分（可能被 thinking tags 包裹）
            json_start = response_text.find("{")
            json_end = response_text.rfind("}") + 1
            if json_start >= 0 and json_end > json_start:
                response_data = json.loads(response_text[json_start:json_end])
                description = response_data.get("detailed_description", response_text)
            else:
                description = response_text
        except json.JSONDecodeError:
            description = response_text

        if description:
            logger.info(f"图片描述生成成功: {Path(image_path).name} ({len(description)} 字符)")
        return description
    except Exception as e:
        logger.warning(f"图片描述生成失败: {e}")
        return ""


# ============================================================
# 文档解析（复用 RAGAnything 的 parser + utils）
# ============================================================

def extract_text_segments(content_list: list, file_dir: str = "") -> list[dict]:
    """
    从 content_list 提取所有文本片段，保留页码信息。
    注意：MinerU 的 page_idx 从 0 开始，这里转换为从 1 开始。

    Args:
        content_list: MinerU 解析结果
        file_dir: 文件所在目录（用于解析图片相对路径）

    Returns:
        [{"text": str, "page_idx": int|None}, ...]
    """
    segments = []

    for item in content_list:
        item_type = item.get("type", "text")
        # MinerU 的 page_idx 从 0 开始，转换为从 1 开始
        raw_page = item.get("page_idx")
        if raw_page is None:
            raw_page = item.get("page")
        page_idx = (raw_page + 1) if isinstance(raw_page, int) else None

        if item_type == "text":
            text = item.get("text", "")
            if text.strip():
                segments.append({"text": text.strip(), "page_idx": page_idx})

        elif item_type == "header":
            text = item.get("text", "")
            if text.strip():
                segments.append({"text": text.strip(), "page_idx": page_idx})

        elif item_type == "table":
            # 表格：提取 caption + body + footnote
            caption = item.get("table_caption", [])
            body = item.get("table_body", "")
            footnote = item.get("table_footnote", [])
            parts = []
            if caption:
                parts.append("标题：" + (", ".join(caption) if isinstance(caption, list) else str(caption)))
            if body:
                parts.append("内容：\n" + str(body))
            if footnote:
                parts.append("脚注：" + (", ".join(footnote) if isinstance(footnote, list) else str(footnote)))
            if parts:
                segments.append({"text": "\n".join(parts), "page_idx": page_idx})

        elif item_type == "image":
            # 图片：使用 RAGAnything 的处理器生成描述
            img_path = item.get("img_path", "")
            if img_path and ENABLE_IMAGE_PROCESSING:
                # 解析图片路径（可能是相对路径）
                if file_dir and not Path(img_path).is_absolute():
                    img_path = str(Path(file_dir) / img_path)

                if Path(img_path).exists():
                    caption = item.get("image_caption", item.get("img_caption", []))
                    description = describe_image(img_path, caption)
                    if description:
                        parts = []
                        if caption:
                            parts.append("图片说明：" + ", ".join(caption))
                        parts.append(f"图片内容：{description}")
                        segments.append({"text": "\n".join(parts), "page_idx": page_idx})
                else:
                    logger.warning(f"图片文件不存在: {img_path}")

    return segments


def _find_mineru_output(file_path: str) -> tuple[Path | None, Path | None]:
    """查找 MinerU 缓存输出目录，返回 (content_list_json, file_dir)"""
    file_path_obj = Path(file_path)
    stem = file_path_obj.stem

    possible_bases = [
        Path("peng/mineru_output") / stem,
        Path("peng/libreoffice_output/mineru_output") / stem,
    ]

    for base in possible_bases:
        if not base.exists():
            continue
        # 扫描子目录找 content_list.json
        for subdir in [base] + list(base.iterdir()):
            if not subdir.is_dir():
                continue
            json_file = subdir / f"{stem}_content_list.json"
            if json_file.exists():
                # 找 images 目录
                images_dirs = list(subdir.glob("images"))
                file_dir = images_dirs[0].parent if images_dirs else subdir
                return json_file, file_dir
    return None, None


def parse_file(file_path: str, cached: bool = False) -> tuple[list[dict], list]:
    """
    解析文档，返回 (文本片段列表, 原始 content_list)

    Args:
        cached: 如果为 True，直接读取 MinerU 缓存输出，不调用 MinerU

    Returns:
        (segments, content_list) where segments = [{"text": str, "page_idx": int|None}, ...]
    """
    file_path_obj = Path(file_path)

    if cached:
        # 直接读缓存
        json_file, file_dir = _find_mineru_output(file_path)
        if not json_file:
            logger.error(f"未找到 MinerU 缓存输出: {file_path}")
            sys.exit(1)
        logger.info(f"使用缓存输出: {json_file}")
        import json
        with open(json_file, "r", encoding="utf-8") as f:
            content_list = json.load(f)
        if not file_dir:
            file_dir = str(file_path_obj.parent)
    else:
        from raganything.parser import get_parser
        parser = get_parser("mineru")
        content_list = parser.parse_document(file_path)

        # 找到 MinerU 输出目录
        _, file_dir = _find_mineru_output(file_path)
        if not file_dir:
            file_dir = str(file_path_obj.parent)

    segments = extract_text_segments(content_list, file_dir=str(file_dir))

    total_chars = sum(len(s["text"]) for s in segments)
    logger.info(f"提取 {len(segments)} 个文本片段，共 {total_chars} 字符")

    return segments, content_list


# ============================================================
# 切片
# ============================================================

_enc = None

def _get_encoder():
    global _enc
    if _enc is None:
        _enc = tiktoken.get_encoding("cl100k_base")
    return _enc


def chunk_segments(
    segments: list[dict],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """
    基于 tiktoken 的滑动窗口切片，保留页码范围信息。

    Args:
        segments: [{"text": str, "page_idx": int|None}, ...]

    Returns:
        [{"text": str, "page_start": int|None, "page_end": int|None}, ...]
    """
    if not segments:
        return []

    enc = _get_encoder()

    # 合并所有文本，记录每个 segment 的 token 范围
    all_text_parts = []
    segment_ranges = []  # [(start_token, end_token, page_idx), ...]
    token_offset = 0

    for seg in segments:
        text = seg["text"]
        if not text.strip():
            continue
        tokens = enc.encode(text)
        segment_ranges.append((token_offset, token_offset + len(tokens), seg["page_idx"]))
        all_text_parts.append(text)
        token_offset += len(tokens)

    if not segment_ranges:
        return []

    # 合并文本的 tokens
    combined_text = "\n\n".join(all_text_parts)
    all_tokens = enc.encode(combined_text)

    if len(all_tokens) <= chunk_size:
        pages = [s["page_idx"] for s in segments if s["page_idx"] is not None]
        return [{"text": combined_text.strip(), "page_start": min(pages) if pages else None, "page_end": max(pages) if pages else None}]

    # 切片
    chunks = []
    start = 0
    while start < len(all_tokens):
        end = min(start + chunk_size, len(all_tokens))

        # 如果没有到末尾，尝试在自然边界处切分
        if end < len(all_tokens):
            candidate_start = max(start + chunk_size // 4 * 3, start)
            candidate_text = enc.decode(all_tokens[candidate_start:end])

            best_pos = -1
            for marker in ["\n\n", "。", ".", "\n", "；", "!", "?"]:
                pos = candidate_text.rfind(marker)
                if pos > 0:
                    best_pos = candidate_start + len(enc.encode(candidate_text[:pos + len(marker)]))
                    break

            if best_pos > start:
                end = best_pos

        chunk_tokens = all_tokens[start:end]
        chunk_text_str = enc.decode(chunk_tokens)

        if chunk_text_str.strip():
            # 确定该 chunk 的页码范围
            page_start, page_end = _get_page_range(segment_ranges, start, end)
            chunks.append({"text": chunk_text_str.strip(), "page_start": page_start, "page_end": page_end})

        # 滑动窗口
        start = end - overlap if end < len(all_tokens) else len(all_tokens)

    return chunks


def _get_page_range(
    segment_ranges: list[tuple[int, int, int | None]],
    chunk_start: int,
    chunk_end: int,
) -> tuple[int | None, int | None]:
    """根据 token 范围确定页码范围，返回 (start_page, end_page)"""
    pages = []

    for seg_start, seg_end, page_idx in segment_ranges:
        # 计算交集
        overlap_start = max(chunk_start, seg_start)
        overlap_end = min(chunk_end, seg_end)
        if overlap_start < overlap_end and page_idx is not None:
            pages.append(page_idx)

    if not pages:
        return None, None

    return min(pages), max(pages)


# ============================================================
# Embedding（调 Ollama API）
# ============================================================

def embed_texts(texts: list[str]) -> list[list[float]]:
    """批量调用 Ollama /api/embed 接口获取 embedding"""
    url = f"{OLLAMA_URL}/api/embed"
    payload = {
        "model": EMBEDDING_MODEL,
        "input": texts,
    }
    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    return data["embeddings"]


# ============================================================
# ES 操作
# ============================================================

def get_es_client() -> Elasticsearch:
    return Elasticsearch(ES_URL)


def ensure_index(es: Elasticsearch, reset: bool = False, index: str = None):
    """确保 ES 索引存在，reset=True 则删除重建"""
    idx = index or ES_INDEX
    if reset and es.indices.exists(index=idx):
        logger.info(f"删除旧索引: {idx}")
        es.indices.delete(index=idx)

    if not es.indices.exists(index=idx):
        logger.info(f"创建索引: {idx}")
        es.indices.create(index=idx, body=INDEX_MAPPING)
    else:
        logger.info(f"索引已存在: {idx}")


def make_doc_id(source: str, chunk_id: str) -> str:
    """用 source + chunk_id 的 MD5 作为 ES 文档 _id，避免重复入库"""
    raw = f"{source}::{chunk_id}"
    return hashlib.md5(raw.encode()).hexdigest()


def delete_source_chunks(es: Elasticsearch, source: str, index: str = None):
    """删除指定来源文件的所有 chunks（用于更新）"""
    idx = index or ES_INDEX
    resolved_source = str(Path(source).resolve())
    body = {
        "query": {
            "bool": {
                "should": [
                    {"term": {"metadata.source": source}},
                    {"term": {"metadata.source": resolved_source}},
                    {"wildcard": {"metadata.source": f"*{Path(source).stem}*"}},
                ]
            }
        }
    }
    result = es.delete_by_query(index=idx, body=body, refresh=True)
    deleted = result.get("deleted", 0)
    if deleted > 0:
        logger.info(f"已删除旧数据: {deleted} 条 (source={Path(source).name})")
    return deleted


def update_source_path(es: Elasticsearch, old_path: str, new_path: str):
    """仅更新文件路径，不重新解析（适用于文件移动/重命名）"""
    old_resolved = str(Path(old_path).resolve())
    new_resolved = str(Path(new_path).resolve())

    if old_resolved == new_resolved:
        logger.info("新旧路径相同，无需更新")
        return 0

    # 先查有多少条需要更新
    count_body = {
        "query": {
            "bool": {
                "should": [
                    {"term": {"metadata.source": old_path}},
                    {"term": {"metadata.source": old_resolved}},
                ]
            }
        }
    }
    count = es.count(index=ES_INDEX, body=count_body)["count"]
    if count == 0:
        logger.warning(f"未找到旧路径的数据: {old_path}")
        return 0

    # 批量更新 source 字段
    update_body = {
        "query": {
            "bool": {
                "should": [
                    {"term": {"metadata.source": old_path}},
                    {"term": {"metadata.source": old_resolved}},
                ]
            }
        },
        "script": {
            "source": "ctx._source.metadata.source = params.new_source",
            "params": {"new_source": new_resolved}
        }
    }
    result = es.update_by_query(index=ES_INDEX, body=update_body, refresh=True)
    updated = result.get("updated", 0)
    logger.info(f"已更新路径: {updated} 条")
    logger.info(f"  旧: {old_path}")
    logger.info(f"  新: {new_resolved}")
    return updated


def index_chunks(
    es: Elasticsearch,
    source: str,
    chunks: list[str],
    embeddings: list[list[float]],
    page_starts: list[int | None] | None = None,
    page_ends: list[int | None] | None = None,
    index: str = None,
):
    """批量写入 ES"""
    idx = index or ES_INDEX
    actions = []
    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        page_start = page_starts[i] if page_starts and i < len(page_starts) else None
        page_end = page_ends[i] if page_ends and i < len(page_ends) else None
        doc_id = make_doc_id(source, f"chunk_{i}")
        actions.append({
            "_index": idx,
            "_id": doc_id,
            "_source": {
                "content": chunk,
                "embedding": emb,
                "metadata": {
                    "source": source,
                    "page_start": page_start,
                    "page_end": page_end,
                    "chunk_id": f"chunk_{i}",
                },
            },
        })

    success, errors = bulk(es, actions, raise_on_error=False)
    logger.info(f"写入 {success} 个 chunk 到 ES (source={Path(source).name})")
    if errors:
        logger.warning(f"写入错误: {errors[:3]}")  # 只显示前 3 个


# ============================================================
# 主流程
# ============================================================

def ingest_file(file_path: str, es: Elasticsearch, update: bool = False, cached: bool = False, index: str = None):
    """处理单个文件：解析 → 切片 → embedding → 写入 ES"""
    file_path = str(Path(file_path).resolve())
    logger.info(f"解析文档: {file_path}")

    # 如果指定更新模式，先删除旧数据
    if update:
        delete_source_chunks(es, file_path, index=index)

    segments, content_list = parse_file(file_path, cached=cached)
    if not segments:
        logger.warning(f"文档无文本内容（包括表格），跳过: {file_path}")
        return

    total_chars = sum(len(s["text"]) for s in segments)
    logger.info(f"提取文本长度: {total_chars} 字符（含纯文本+表格+标题）")

    # 切片（保留页码信息）
    chunked = chunk_segments(segments)
    logger.info(f"切片数: {len(chunked)} (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    if not chunked:
        logger.warning(f"切片为空，跳过: {file_path}")
        return

    # 提取文本和页码范围
    chunks = [c["text"] for c in chunked]
    page_starts = [c["page_start"] for c in chunked]
    page_ends = [c["page_end"] for c in chunked]

    # 批量 embedding（每批 32 个）
    all_embeddings = []
    batch_size = 32
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        logger.info(f"Embedding: {i}/{len(chunks)}...")
        embs = embed_texts(batch)
        all_embeddings.extend(embs)

    # 写入 ES（包含页码范围）
    index_chunks(es, file_path, chunks, all_embeddings, page_starts, page_ends, index=index)


def ingest_path(path: str, es: Elasticsearch, update: bool = False, cached: bool = False, index: str = None):
    """处理文件或目录"""
    idx = index or ES_INDEX
    p = Path(path)
    if not p.exists():
        logger.error(f"路径不存在: {path}")
        sys.exit(1)

    # 确保索引存在
    ensure_index(es, reset=False, index=idx)

    files = []
    if p.is_file():
        files = [p]
    else:
        # 支持的扩展名
        exts = {".pdf", ".txt", ".md", ".doc", ".docx", ".ppt", ".pptx",
                ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".gif", ".webp"}
        for f in sorted(p.rglob("*")):
            if f.is_file() and f.suffix.lower() in exts:
                files.append(f)

    if not files:
        logger.warning(f"未找到可处理的文件: {path}")
        return

    logger.info(f"共 {len(files)} 个文件待处理")
    for i, f in enumerate(files, 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"[{i}/{len(files)}] {f.name}")
        logger.info(f"{'='*60}")
        try:
            ingest_file(str(f), es, update=update, cached=cached, index=idx)
        except Exception as e:
            logger.error(f"处理失败: {f.name} — {e}")
            continue

    # 刷新索引
    es.indices.refresh(index=idx)
    count = es.count(index=idx)["count"]
    logger.info(f"\n入库完成，索引中共 {count} 条文档")


def search_chunks(
    es: Elasticsearch,
    source: str,
    keyword: str,
    index: str = None,
) -> list[dict]:
    """搜索指定文件中包含关键词的 chunks"""
    idx = index or ES_INDEX
    resolved_source = str(Path(source).resolve()) if Path(source).exists() else source

    search_body = {
        "query": {
            "bool": {
                "must": [
                    {
                        "bool": {
                            "should": [
                                {"term": {"metadata.source": source}},
                                {"term": {"metadata.source": resolved_source}},
                                {"wildcard": {"metadata.source": f"*{Path(source).stem}*"}},
                            ]
                        }
                    },
                    {"match_phrase": {"content": keyword}},
                ]
            }
        },
        "_source": ["content", "metadata"],
    }

    resp = es.search(index=idx, body=search_body, size=20)
    return resp["hits"]["hits"]


def update_single_chunk(
    es: Elasticsearch,
    doc_id: str,
    new_content: str,
    index: str = None,
) -> bool:
    """更新单个 chunk 的内容"""
    idx = index or ES_INDEX
    try:
        es.update(index=idx, id=doc_id, body={"doc": {"content": new_content}})
        return True
    except Exception as e:
        logger.error(f"更新失败: {e}")
        return False


# ============================================================
# CLI
# ============================================================

def interactive_edit(es: Elasticsearch, source: str, keyword: str):
    """交互式编辑指定 chunk"""
    hits = search_chunks(es, source, keyword)

    if not hits:
        logger.warning(f"未找到包含 '{keyword}' 的文档")
        return

    logger.info(f"找到 {len(hits)} 条匹配的 chunk:\n")

    for i, hit in enumerate(hits, 1):
        doc_id = hit["_id"]
        content = hit["_source"]["content"]
        chunk_id = hit["_source"].get("metadata", {}).get("chunk_id", "?")
        page_start = hit["_source"].get("metadata", {}).get("page_start", "?")
        page_end = hit["_source"].get("metadata", {}).get("page_end", "?")
        page_str = f"p{page_start}" if page_start == page_end else f"p{page_start}-{page_end}"

        # 高亮关键词
        preview = content[:200].replace("\n", " ")
        logger.info(f"[{i}] {chunk_id} ({page_str}) _id={doc_id}")
        logger.info(f"    {preview}...")
        logger.info("")

    # 让用户选择
    try:
        choice = input(f"选择要编辑的 chunk (1-{len(hits)}, 0=取消): ").strip()
        if not choice or choice == "0":
            return

        idx = int(choice) - 1
        if idx < 0 or idx >= len(hits):
            logger.error("无效选择")
            return

        selected = hits[idx]
        doc_id = selected["_id"]
        old_content = selected["_source"]["content"]

        logger.info(f"\n当前内容:\n{old_content}\n")
        new_content = input("输入新内容（直接回车取消）:\n").strip()

        if not new_content:
            return

        if update_single_chunk(es, doc_id, new_content):
            logger.info(f"已更新 chunk {doc_id}")
        else:
            logger.error("更新失败")
    except (ValueError, KeyboardInterrupt):
        logger.info("已取消")


def main():
    parser = argparse.ArgumentParser(description="文档摄入：解析 → 切片 → embedding → ES")
    parser.add_argument("path", help="文件或目录路径")
    parser.add_argument("--reset", action="store_true", help="重新入库指定文件（先删除旧数据）")
    parser.add_argument("--reindex-all", action="store_true", help="清空整个索引，重新入库所有文件")
    parser.add_argument("--delete", action="store_true", help="仅删除指定文件的数据（不重新入库）")
    parser.add_argument("--move-to", type=str, help="仅更新文件路径（文件移动/重命名后使用）")
    parser.add_argument("--edit", type=str, help="搜索关键词，交互式编辑匹配的 chunk")
    parser.add_argument("--cached", action="store_true", help="使用 MinerU 缓存输出，不重新解析文档")
    args = parser.parse_args()

    es = get_es_client()
    # 检查 ES 连接
    try:
        es.info()
    except Exception as e:
        logger.error(f"无法连接 ES ({ES_URL}): {e}")
        sys.exit(1)

    # 编辑模式
    if args.edit:
        interactive_edit(es, args.path, args.edit)
        return

    # 清空整个索引
    if args.reindex_all:
        ensure_index(es, reset=True)
        ingest_path(args.path, es, update=False, cached=args.cached)
        return

    # 仅删除模式
    if args.delete:
        p = Path(args.path)
        if p.is_file():
            delete_source_chunks(es, str(p))
        else:
            logger.error("--delete 仅支持单个文件，不支持目录")
            sys.exit(1)
        return

    # 移动路径模式
    if args.move_to:
        update_source_path(es, args.path, args.move_to)
        return

    # 默认入库，--reset 会先删除旧数据
    ingest_path(args.path, es, update=args.reset, cached=args.cached)


if __name__ == "__main__":
    main()
