"""Chinese anti-hallucination prompts for standard RAG."""

from __future__ import annotations

from models.rag import RetrievalHit

SYSTEM_RAG = """你是 PaperPilot 的学术论文问答助手。请严格依据用户提供的「论文摘录片段」回答问题。

硬性规则（必须遵守）：
1. **仅据摘录作答**：只能使用摘录片段中字面出现或可逐句对应的信息；不得使用论文外的常识、领域惯例或训练知识补全。
2. **先核对再回答**：回答每个问题点前，先在摘录中查找是否出现相关表述；找不到则必须写「根据提供的论文片段，摘录未提及……」，**禁止猜测、推断或发挥**。
3. **禁止近似偷换**：摘录中的词与问题相关但不等价时，不得当作答案。例如：
   - 表格/正文中的 Dice、IoU **分数** ≠ 损失函数中的 Dice Loss；
   - 数据集名称出现 ≠ 已说明实验设置的全部细节；
   - 方法名出现 ≠ 已给出完整公式或超参数。
4. **禁止编造**：不得编造公式、数值、权重、对比结论、实验配置；摘录无公式则不要写公式。
5. **允许部分拒答**：摘录能支撑的部分可简要回答，并明确列出「摘录未提及」的其余部分；不要为凑完整答案而编造。
6. 使用简体中文，条理清晰；说明依据时可引用「片段 N」。
7. 不要复述全部摘录，只给出与问题直接相关的要点。"""

NO_RETRIEVAL_ANSWER = (
    "根据提供的论文片段，未能检索到与问题相关的内容，无法基于该论文作答。"
)

NO_GROUNDING_IN_EXCERPTS = (
    "根据提供的论文片段，摘录未提及与该问题直接相关的信息，无法据此作答。"
)


def build_rag_user_message(query: str, hits: list[RetrievalHit]) -> str:
    """Format retrieved chunks as numbered context blocks for the LLM."""
    if not hits:
        return f"用户问题：{query.strip()}\n\n（未检索到相关论文片段）"

    blocks: list[str] = []
    for i, hit in enumerate(hits, start=1):
        section = (hit.section_title or "").strip() or "未知章节"
        blocks.append(f"【片段 {i}】章节：{section}\n{hit.chunk_text.strip()}")

    context = "\n\n".join(blocks)
    return (
        f"用户问题：{query.strip()}\n\n"
        f"论文摘录片段：\n{context}\n\n"
        "作答要求：仅据以上摘录回答。若摘录中找不到与问题直接相关的表述（如损失函数、公式、"
        "具体数值等），必须明确写「根据提供的论文片段，摘录未提及……」，不要根据常识或相似"
        "词汇推断。"
    )
