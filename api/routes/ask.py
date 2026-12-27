"""Standard RAG Q&A — sync and streaming."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from models.rag import AgenticAskResponse, AskRequest, AskResponse
from services.agents.agentic_rag import run_agentic_ask
from services.llm import LLMConfigError
from services.rag_pipeline import (
    PaperNotIndexedError,
    iter_ask_answer,
    make_ask_response,
    normalize_search_mode,
    prepare_ask_context,
    run_ask,
)
from services.rag_prompts import NO_RETRIEVAL_ANSWER

router = APIRouter(tags=["ask"])
_log = logging.getLogger("paperpilot.routes.ask")


def _stream_event(payload: dict) -> bytes:
    return (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")


@router.post("/ask", response_model=AskResponse)
async def post_ask(body: AskRequest) -> AskResponse:
    try:
        return await run_ask(body)
    except PaperNotIndexedError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except LLMConfigError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.post("/ask/stream")
async def post_ask_stream(body: AskRequest) -> StreamingResponse:
    async def _agen() -> AsyncIterator[bytes]:
        try:
            hits, search_mode, user_msg = await prepare_ask_context(body)
            if not hits:
                yield _stream_event({"type": "delta", "text": NO_RETRIEVAL_ANSWER})
                final = AskResponse(
                    query=body.query,
                    answer=NO_RETRIEVAL_ANSWER,
                    sources=[],
                    chunks_used=0,
                    search_mode=normalize_search_mode(search_mode),
                )
                yield _stream_event({"type": "final", "data": final.model_dump()})
                return

            pieces: list[str] = []
            for chunk in iter_ask_answer(user_msg or ""):
                if not chunk:
                    continue
                pieces.append(chunk)
                yield _stream_event({"type": "delta", "text": chunk})

            answer = "".join(pieces).strip()
            final = make_ask_response(body, hits, search_mode, answer)
            yield _stream_event({"type": "final", "data": final.model_dump()})
        except PaperNotIndexedError as e:
            yield _stream_event({"type": "error", "detail": str(e), "status": 409})
        except LLMConfigError as e:
            yield _stream_event({"type": "error", "detail": str(e), "status": 503})
        except Exception as e:  # noqa: BLE001
            _log.warning("/ask/stream error: %s", e)
            yield _stream_event({"type": "error", "detail": str(e)})

    return StreamingResponse(_agen(), media_type="application/x-ndjson; charset=utf-8")


@router.post("/ask-agentic", response_model=AgenticAskResponse)
async def post_ask_agentic(body: AskRequest) -> AgenticAskResponse:
    try:
        return await run_agentic_ask(body)
    except PaperNotIndexedError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except LLMConfigError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
