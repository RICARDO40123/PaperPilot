# models/ 目录说明

本目录是 **Python 包**：放 Pydantic 请求/响应模型（`rag.py`、`analysis.py` 等），**不要**在这里放 BGE 权重文件。

## BGE 嵌入模型在哪？

权重在 **`data/embeddings/bge-small-zh-v1.5/`**，已随仓库提供。

若目录缺失，可执行：

```bat
python scripts\download_bge_model.py
```

一般无需设置 `BGE_MODEL_PATH`；`services/rag_config.py` 默认探测 `data/embeddings/bge-small-zh-v1.5`。
