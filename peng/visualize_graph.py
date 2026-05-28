#!/usr/bin/env python
"""
可视化 RAG 知识图谱
读取 GraphML 文件，生成交互式 HTML 可视化页面
"""
import sys
from pathlib import Path

# 检查依赖
try:
    import networkx as nx
except ImportError:
    sys.exit("需要安装 networkx: pip install networkx")

try:
    from pyvis.network import Network
except ImportError:
    sys.exit("需要安装 pyvis: pip install pyvis")


def visualize(graphml_path: str, output_html: str = None):
    G = nx.read_graphml(graphml_path)

    if output_html is None:
        output_html = str(Path(graphml_path).with_suffix(".html"))

    print(f"节点数: {G.number_of_nodes()}")
    print(f"边数:   {G.number_of_edges()}")

    # 创建 pyvis 网络图
    net = Network(
        height="900px",
        width="100%",
        bgcolor="#1a1a2e",
        font_color="white",
        directed=False,
        notebook=False,
    )

    # 收集实体类型用于着色
    type_colors = {}
    color_palette = [
        "#e6194b", "#3cb44b", "#ffe119", "#4363d8",
        "#f58231", "#911eb4", "#42d4f4", "#f032e6",
        "#bfef45", "#fabed4", "#469990", "#dcbeff",
    ]

    # 添加节点
    for node_id, data in G.nodes(data=True):
        entity_type = data.get("entity_type", "UNKNOWN")
        if entity_type not in type_colors:
            type_colors[entity_type] = color_palette[len(type_colors) % len(color_palette)]

        label = str(node_id)
        title_parts = [f"<b>{label}</b>", f"Type: {entity_type}"]
        desc = data.get("description", "")
        if desc:
            # 截断长描述
            if len(desc) > 200:
                desc = desc[:200] + "..."
            title_parts.append(f"Description: {desc}")
        title = "<br>".join(title_parts)

        # 节点大小基于度数
        degree = G.degree(node_id)
        size = max(10, min(50, 8 + degree * 3))

        net.add_node(
            node_id,
            label=label,
            title=title,
            color=type_colors[entity_type],
            size=size,
        )

    # 添加边
    for src, tgt, data in G.edges(data=True):
        keywords = data.get("keywords", "")
        desc = data.get("description", "")
        weight = float(data.get("weight", 1.0))

        title_parts = []
        if keywords:
            title_parts.append(f"Keywords: {keywords}")
        if desc:
            if len(desc) > 150:
                desc = desc[:150] + "..."
            title_parts.append(desc)
        title = "<br>".join(title_parts) if title else ""

        net.add_edge(
            src,
            tgt,
            title=title,
            width=max(1, min(5, weight)),
            color="#ffffff33",
        )

    # 物理引擎配置
    net.set_options("""
    {
        "physics": {
            "forceAtlas2Based": {
                "gravitationalConstant": -50,
                "centralGravity": 0.005,
                "springLength": 150,
                "springConstant": 0.08
            },
            "solver": "forceAtlas2Based",
            "stabilization": {
                "enabled": true,
                "iterations": 200
            }
        },
        "interaction": {
            "hover": true,
            "tooltipDelay": 100,
            "navigationButtons": true,
            "keyboard": true
        }
    }
    """)

    net.save_graph(output_html)
    print(f"可视化已保存到: {output_html}")

    # 添加图例
    legend_html = "<div style='position:fixed;top:10px;right:10px;background:#2a2a3e;padding:10px;border-radius:8px;color:white;font-size:13px;z-index:9999;'>"
    legend_html += "<b>Entity Types</b><br>"
    for etype, color in type_colors.items():
        legend_html += f"<span style='color:{color}'>●</span> {etype}<br>"
    legend_html += "</div>"

    with open(output_html, "r", encoding="utf-8") as f:
        content = f.read()
    content = content.replace("</body>", legend_html + "</body>")
    with open(output_html, "w", encoding="utf-8") as f:
        f.write(content)

    return output_html


if __name__ == "__main__":
    graphml = sys.argv[1] if len(sys.argv) > 1 else str(
        Path(__file__).parent / "rag_storage_d6" / "graph_chunk_entity_relation.graphml"
    )
    output = sys.argv[2] if len(sys.argv) > 2 else None
    visualize(graphml, output)
