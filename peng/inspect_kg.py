#!/usr/bin/env python
"""
知识图谱查看工具：查看已构建的知识图谱内容

用法：
  python peng/inspect_kg.py                    # 概览
  python peng/inspect_kg.py --entities 20      # 查看前 20 个实体
  python peng/inspect_kg.py --relations 20     # 查看前 20 个关系
  python peng/inspect_kg.py --search "栎社树"  # 搜索关键词
  python peng/inspect_kg.py --stats            # 统计信息
  python peng/inspect_kg.py --graph            # 图谱概览（实体+关系数量）
"""

import os
import sys
import json
import argparse
from pathlib import Path

# 默认存储目录
DEFAULT_STORAGE = str(Path(__file__).parent / "rag_storage_zz")


def load_json(filepath):
    """加载 JSON 文件"""
    if not os.path.exists(filepath):
        return {}
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def show_stats(storage_dir):
    """显示统计信息"""
    entities = load_json(os.path.join(storage_dir, "kv_store_full_entities.json"))
    relations = load_json(os.path.join(storage_dir, "kv_store_full_relations.json"))
    text_chunks = load_json(os.path.join(storage_dir, "kv_store_text_chunks.json"))

    print(f"\n{'═' * 60}")
    print(f"知识图谱统计: {storage_dir}")
    print(f"{'═' * 60}")
    print(f"  实体数量:   {len(entities)}")
    print(f"  关系数量:   {len(relations)}")
    print(f"  文本块数量: {len(text_chunks)}")
    print(f"{'═' * 60}")

    # 统计实体类型
    entity_types = {}
    for eid, edata in entities.items():
        etype = edata.get("entity_type", "unknown")
        entity_types[etype] = entity_types.get(etype, 0) + 1

    if entity_types:
        print(f"\n实体类型分布:")
        for etype, count in sorted(entity_types.items(), key=lambda x: -x[1]):
            print(f"  {etype}: {count}")

    return entities, relations, text_chunks


def show_entities(storage_dir, limit=20):
    """显示实体"""
    entities = load_json(os.path.join(storage_dir, "kv_store_full_entities.json"))

    print(f"\n{'─' * 60}")
    print(f"实体列表（前 {limit} 个，共 {len(entities)} 个）")
    print(f"{'─' * 60}")

    for i, (eid, edata) in enumerate(entities.items()):
        if i >= limit:
            break
        name = edata.get("entity_name", eid)
        etype = edata.get("entity_type", "unknown")
        desc = edata.get("description", "")[:80]
        print(f"  [{i+1}] {name} ({etype})")
        print(f"      {desc}...")


def show_relations(storage_dir, limit=20):
    """显示关系"""
    relations = load_json(os.path.join(storage_dir, "kv_store_full_relations.json"))

    print(f"\n{'─' * 60}")
    print(f"关系列表（前 {limit} 个，共 {len(relations)} 个）")
    print(f"{'─' * 60}")

    for i, (rid, rdata) in enumerate(relations.items()):
        if i >= limit:
            break
        src = rdata.get("src_id", "?")
        tgt = rdata.get("tgt_id", "?")
        desc = rdata.get("description", "")[:60]
        print(f"  [{i+1}] {src} → {tgt}")
        print(f"      {desc}...")


def search_kg(storage_dir, keyword):
    """搜索实体和关系"""
    entities = load_json(os.path.join(storage_dir, "kv_store_full_entities.json"))
    relations = load_json(os.path.join(storage_dir, "kv_store_full_relations.json"))

    print(f"\n{'─' * 60}")
    print(f"搜索: {keyword}")
    print(f"{'─' * 60}")

    # 搜索实体
    print(f"\n实体匹配:")
    found = 0
    for eid, edata in entities.items():
        name = edata.get("entity_name", "")
        desc = edata.get("description", "")
        if keyword in name or keyword in desc:
            found += 1
            etype = edata.get("entity_type", "unknown")
            print(f"  {name} ({etype})")
            print(f"    {desc[:100]}...")
    if found == 0:
        print("  (无匹配)")

    # 搜索关系
    print(f"\n关系匹配:")
    found = 0
    for rid, rdata in relations.items():
        desc = rdata.get("description", "")
        src = rdata.get("src_id", "")
        tgt = rdata.get("tgt_id", "")
        if keyword in desc or keyword in src or keyword in tgt:
            found += 1
            print(f"  {src} → {tgt}")
            print(f"    {desc[:100]}...")
    if found == 0:
        print("  (无匹配)")


def show_graph_overview(storage_dir):
    """图谱概览"""
    entities = load_json(os.path.join(storage_dir, "kv_store_full_entities.json"))
    relations = load_json(os.path.join(storage_dir, "kv_store_full_relations.json"))

    print(f"\n{'═' * 60}")
    print(f"知识图谱概览")
    print(f"{'═' * 60}")
    print(f"  实体: {len(entities)}")
    print(f"  关系: {len(relations)}")

    # 显示前 10 个实体和关系
    print(f"\n前 10 个实体:")
    for i, (eid, edata) in enumerate(entities.items()):
        if i >= 10:
            break
        name = edata.get("entity_name", eid)
        etype = edata.get("entity_type", "?")
        print(f"  {name} ({etype})")

    print(f"\n前 10 个关系:")
    for i, (rid, rdata) in enumerate(relations.items()):
        if i >= 10:
            break
        src = rdata.get("src_id", "?")
        tgt = rdata.get("tgt_id", "?")
        desc = rdata.get("description", "")[:40]
        print(f"  {src} → {tgt}: {desc}...")


def main():
    parser = argparse.ArgumentParser(description="知识图谱查看工具")
    parser.add_argument("--dir", default=DEFAULT_STORAGE, help="存储目录")
    parser.add_argument("--stats", action="store_true", help="统计信息")
    parser.add_argument("--entities", type=int, nargs="?", const=20, help="查看实体")
    parser.add_argument("--relations", type=int, nargs="?", const=20, help="查看关系")
    parser.add_argument("--search", type=str, help="搜索关键词")
    parser.add_argument("--graph", action="store_true", help="图谱概览")
    args = parser.parse_args()

    if not os.path.exists(args.dir):
        print(f"错误: 存储目录不存在: {args.dir}")
        sys.exit(1)

    if args.stats:
        show_stats(args.dir)
    elif args.entities is not None:
        show_entities(args.dir, args.entities)
    elif args.relations is not None:
        show_relations(args.dir, args.relations)
    elif args.search:
        search_kg(args.dir, args.search)
    elif args.graph:
        show_graph_overview(args.dir)
    else:
        # 默认显示概览
        show_stats(args.dir)
        show_graph_overview(args.dir)


if __name__ == "__main__":
    main()
