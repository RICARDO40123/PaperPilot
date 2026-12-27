# PaperPilot

ywc的Python期末大作业：
基于 Streamlit + FastAPI 的论文阅读辅助工具：支持 PDF 抽取、双栏翻译阅读、全文分析、综合综述、精读建议与论文问答（RAG）。

## 功能


| 模块       | 说明                                                        |
| -------- | --------------------------------------------------------- |
| 多论文会话    | 一次上传多篇 PDF，切换「当前论文」后，阅读器、翻译、分析、问答等按篇隔离                    |
| 双栏阅读器    | 左侧页图、右侧整页翻译（流式输出，结果缓存）                                    |
| 等待时背单词   | 基于 `IELTSword/ielts/ielts.xls` 与正文匹配雅思词汇；不足 40 个时随机补足     |
| 全文分析     | 8 维度填表 + PaperNote，均流式生成，可下载 Markdown                     |
| 综合综述     | 勾选多篇 PaperNote 聚合生成文献综述；可选开启跨论文原文检索（`REVIEW_RAG_ENABLED`） |
| 精读建议     | 自然语言需求 → 结构化意图 → 是否精读建议；索引就绪时优先用检索片段                      |
| 论文问答 RAG | 上传后自动建索引；标准 / Agentic 两种问答模式，展示答案与引用来源                    |


下载文件命名：`原PDF文件名_*.md`；综合综述为所选论文名拼接前缀。

## 环境要求

- Python 3.10+
- 安装依赖：`pip install -r requirements.txt`
- 复制配置：`copy .env.example .env`（Linux/macOS 用 `cp .env.example .env`）

**首次使用必做**：在 `.env` 中填写 `OPENAI_API_KEY`（作者不提供 Key，请自行申请阿里云百炼等兼容接口）。未配置时 PDF 抽取、双栏阅读原文仍可用，但翻译 / 全文分析 / 精读 / 论文问答不可用。修改 `.env` 后需重启 uvicorn 后端。


| 能力                  | 依赖                                                   |
| ------------------- | ---------------------------------------------------- |
| PDF 抽取 / 按页渲染 / 背单词 | `BACKEND_URL`；`pymupdf`、`xlrd`                       |
| 翻译 / 精读 / 全文分析      | `OPENAI_API_KEY`；可选 `OPENAI_BASE_URL`、`OPENAI_MODEL` |
| RAG 问答              | 上述配置 + BGE 模型（已随仓库提供，见 `data/embeddings/`）           |


默认模型接口为阿里云百炼兼容模式（`OPENAI_BASE_URL` / `OPENAI_MODEL` 见 `.env.example`）。

日志默认写入 `logs/`（`backend.log`、`streamlit.log`），可通过 `LOG_LEVEL`、`PAPERPILOT_LOG_DIR` 调整。

## 启动

需两个终端，均在项目根目录执行。

**终端 A — 后端**

```bat
uvicorn api.main:app --reload --port 8000
```

**终端 B — 前端**

```bat
streamlit run app.py --server.port 8501
```

也可使用脚本（任选其一）：

```powershell
# Windows PowerShell
powershell -ExecutionPolicy Bypass -File .\scripts\start_backend.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\start_frontend.ps1
```

```bash
# Git Bash / WSL
bash scripts/start_backend.sh
bash scripts/start_frontend.sh
```

浏览器打开 `http://127.0.0.1:8501`。API 文档：`http://127.0.0.1:8000/docs`（根路径 `/` 无页面，访问 `/health` 做健康检查）。

## RAG 问答

向**当前论文**提问，流程为分块 → 混合检索（BM25 + 向量）→ 大模型生成；Agentic 模式支持多轮检索与越界拒答。

BGE 嵌入模型已包含在 `data/embeddings/bge-small-zh-v1.5/`（勿与 Python 包 `models/` 混放）。若目录缺失，可执行 `python scripts\download_bge_model.py` 重新下载。

论文索引数据在 `data/rag_index/`（按上传 PDF 本地生成，不入库）。

主要 API：`POST /index/submit`、`GET /index/status/{paper_id}`、`POST /ask`、`POST /ask/stream`、`POST /ask-agentic`。配置项见 `.env.example` 中 `RAG_`*、`BGE_*`、`AGENTIC_*`。

使用建议：等索引完成后再问细节题；细节题可将 `RAG_TOP_K` 设为 8～10；结合引用片段核对答案；设 `RAG_DEBUG=true` 可预览检索结果。

精读、PaperNote 在索引就绪时也会自动注入检索片段（`READING_RAG_TOP_K`、`ANALYZE_RAG_TOP_K`）。

## 项目结构

```
api/          FastAPI 路由
app.py        Streamlit 前端
models/       Pydantic 数据模型
services/     业务逻辑（解析、翻译、分析、RAG、Agentic 等）
scripts/      启动脚本、BGE 下载、RAG 离线评估
tests/        单元测试
data/         嵌入模型（已入库）+ 论文索引（本地生成，不入库）
IELTSword/    雅思词表资源
```

## 离线评估（可选）

对已索引论文批量提问，对比标准 RAG、Agentic RAG 与截断正文基线：

```bat
python scripts\eval_rag.py --paper-id <paper_id> --dry-run
python scripts\eval_rag.py --paper-id <paper_id>
python scripts\eval_rag.py --paper-id <paper_id> --baseline-truncate
```

问题集：`scripts/eval_questions.jsonl`。结果 CSV 写入 `scripts/eval_results/`（不入库）。

## 常见问题

- **健康检查 502/503**：检查 `BACKEND_URL`；若开了系统代理/VPN，确认能直连 `127.0.0.1`（前端已对后端请求关闭环境代理）。
- **RAG 无结果**：确认 `data/embeddings/bge-small-zh-v1.5/` 存在、索引状态为 done，必要时重新上传并提交索引。
- **torch 安装失败（Windows）**：先装 CPU 版再装其余依赖（见 `requirements.txt` 顶部注释）。

## 许可与致谢

`IELTSword` 等第三方内容见各子目录内 `LICENSE` / 说明。