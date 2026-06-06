"""共用配置：ES、Embedding、切片参数，全部从环境变量读取。"""

import os

ES_URL = os.getenv("ES_URL", "http://localhost:9200")
ES_INDEX = os.getenv("ES_INDEX", "rag_docs")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))

# 多模态模型配置（用于图片理解）
VISION_MODEL = os.getenv("VISION_MODEL", "qwen3-vl:8b")
ENABLE_IMAGE_PROCESSING = os.getenv("ENABLE_IMAGE_PROCESSING", "true").lower() == "true"

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "64"))

# ES 索引映射
INDEX_MAPPING = {
    "mappings": {
        "properties": {
            "content": {"type": "text", "analyzer": "standard"},
            "embedding": {
                "type": "dense_vector",
                "dims": EMBEDDING_DIM,
                "index": True,
                "similarity": "cosine",
            },
            "metadata": {
                "properties": {
                    "source": {"type": "keyword"},
                    "page_idx": {"type": "integer"},
                    "page_start": {"type": "integer"},
                    "page_end": {"type": "integer"},
                    "chunk_id": {"type": "keyword"},
                }
            },
        }
    }
}
