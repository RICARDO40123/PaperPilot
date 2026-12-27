"""Runtime context passed into agentic RAG nodes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentContext:
    max_retrieval_attempts: int
    guardrail_threshold: int
