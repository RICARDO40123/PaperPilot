"""Prompts for agentic RAG nodes."""

from __future__ import annotations

from models.rag import RetrievalHit

SYSTEM_GUARDRAIL = """你是学术论文问答助手，负责判断用户问题是否与「阅读、理解某篇学术论文」相关。

无关示例：天气、做饭、股票行情、闲聊、与论文无关的编程作业。
相关示例：论文方法、实验设置、结论、数据集、贡献、某章节内容、作者提出的观点。

只输出一个 JSON 对象，不要其他文字：
{"in_scope": true或false, "score": 0到100的整数, "reason": "简短中文说明"}"""

SYSTEM_GRADE = """你是检索质量评估员。根据用户问题和检索到的论文片段，判断这些片段是否足以回答问题。

规则：
- 若用户问**具体数据集名称/来源**，片段中必须出现明确的数据集名、benchmark 名，或 "we evaluate on …" / "training set" 等实验设置描述；**仅出现泛化的 dataset 一词（如 method 段讨论「与 dataset 相关」）判为不相关**。
- 若用户问损失函数，片段中须出现 loss/objective 的明确表述，不能仅有 Dice/IoU 分数表格。
- 其他问题：至少一条片段与问题主题明显相关则 relevant 为 true。
- 所有片段完全无关时 relevant 为 false。

只输出 JSON：{"relevant": true或false, "reason": "简短中文说明"}"""

SYSTEM_REWRITE = """用户问题在论文检索中未找到足够相关内容。请将问题改写为更利于学术文献检索的查询：
- 保留原意，可补充同义词、英文术语、方法名
- 一句完整问句，不要解释

只输出 JSON：{"rewritten_query": "改写后的查询"}"""

OUT_OF_SCOPE_ANSWER = (
    "该问题与当前论文阅读无关，我无法基于论文内容作答。请提出与论文方法、实验或结论相关的问题。"
)


def guardrail_user_message(query: str) -> str:
    return f"用户问题：{query.strip()}"


def grade_user_message(query: str, hits: list[RetrievalHit]) -> str:
    if not hits:
        return f"用户问题：{query.strip()}\n\n（未检索到任何片段）"

    blocks: list[str] = []
    for i, hit in enumerate(hits[:8], start=1):
        section = (hit.section_title or "").strip() or "未知章节"
        excerpt = hit.chunk_text.strip()
        if len(excerpt) > 600:
            excerpt = excerpt[:599] + "…"
        blocks.append(f"【片段 {i}】章节：{section}\n{excerpt}")

    ctx = "\n\n".join(blocks)
    return f"用户问题：{query.strip()}\n\n检索片段：\n{ctx}"


def rewrite_user_message(query: str, attempt: int) -> str:
    return f"原始问题：{query.strip()}\n当前为第 {attempt} 次检索尝试后的改写。"
