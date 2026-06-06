# rag_retrieve — 轻量 RAG 检索引擎

只做文档摄入 + 向量搜索 + 重排序，不构建知识图谱，不调用外部 API。

## 组件

| 文件 | 说明 |
|------|------|
| `config.py` | 共用配置（ES、embedding、切片参数） |
| `ingest.py` | 文档解析 → 切片 → embedding → 写入 ES |
| `query.py` | 查询 → ES kNN 检索 → rerank → 输出上下文 |
| `requirements.txt` | 额外依赖 |

## 复用

- `raganything.parser.get_parser("mineru")` — 文档解析
- `raganything.utils.separate_content()` — 分离纯文本
- `peng/rerank_server.py` 的 `local_rerank()` — rerank

## 配置

从环境变量读取，带默认值：

| 配置 | 默认值 | 说明 |
|------|--------|------|
| `ES_URL` | `http://localhost:9200` | ES 地址 |
| `ES_INDEX` | `rag_docs` | 索引名 |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama 地址 |
| `EMBEDDING_MODEL` | `nomic-embed-text:latest` | embedding 模型 |
| `EMBEDDING_DIM` | `768` | 向量维度 |
| `CHUNK_SIZE` | `512` | 切片 token 数 |
| `CHUNK_OVERLAP` | `64` | 切片重叠 token 数 |

## 用法

```bash
# 安装依赖
pip install -r peng/rag_retrieve/requirements.txt

# 文档入库
python peng/rag_retrieve/ingest.py peng/庄子.pdf
python peng/rag_retrieve/ingest.py peng/ --reset   # 清空后重新入库

# 查询
python peng/rag_retrieve/query.py "庄子说了什么？"  # 单次
python peng/rag_retrieve/query.py                   # 交互式
```

## 流程

### Ingest
```
文档 → MinerU parse → separate_content(纯文本)
  → tiktoken 滑动窗口切片(段落边界优先)
  → Ollama /api/embed 批量 embedding
  → bulk 写入 ES (MD5 去重)
```

### Query
```
查询 → Ollama embedding → ES kNN(top_k=20)
  → bge-reranker 重排序 → 返回 top_n(含原文+来源)
```
