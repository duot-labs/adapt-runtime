"""
API endpoints for adapt-runtime server.
"""

import time
import uuid
from typing import Any
from fastapi import APIRouter, HTTPException, Depends, Request
from fastapi.responses import StreamingResponse

from adapt_runtime.execution.engine import AdaptExecutionEngine
from adapt_runtime.execution.session import PriorityClass
from adapt_runtime.server.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ChoiceMessage,
    UsageInfo,
    AgentExecuteRequest,
    ToolResumeRequest,
)

router = APIRouter()


def get_engine(request: Request) -> AdaptExecutionEngine:
    """Dependency resolver for global AdaptExecutionEngine instance."""
    return request.app.state.engine


@router.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def create_chat_completion(
    req: ChatCompletionRequest,
    engine: AdaptExecutionEngine = Depends(get_engine)
) -> ChatCompletionResponse:
    """
    OpenAI-compatible chat completion endpoint with prefix locality routing
    and stateful KV-cache reuse across multi-turn agent conversations.
    """
    # Find or create session
    session_id = req.session_id or f"sess_chat_{uuid.uuid4().hex[:8]}"
    try:
        session = engine.get_session(session_id)
    except KeyError:
        # Extract system prompt if present in messages
        sys_prompt = ""
        for msg in req.messages:
            if msg.role == "system":
                sys_prompt = msg.content
                break
        session = engine.create_session(
            session_id=session_id,
            system_prompt=sys_prompt,
            priority_class=PriorityClass(req.priority_class)
        )

    # Extract user prompt (last user message)
    user_prompt = ""
    for msg in reversed(req.messages):
        if msg.role == "user":
            user_prompt = msg.content
            break

    # Execute step
    step_result = await engine.execute_step(
        session_id=session.session_id,
        prompt=user_prompt,
        max_tokens=req.max_tokens
    )

    out_text = step_result["text"]
    out_tokens = len(out_text.split())

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        created=int(time.time()),
        model=req.model,
        choices=[
            Choice(
                index=0,
                message=ChoiceMessage(role="assistant", content=out_text),
                finish_reason="tool_calls" if step_result["status"] == "TOOL_PAUSED" else "stop"
            )
        ],
        usage=UsageInfo(
            prompt_tokens=len(session.token_history),
            completion_tokens=out_tokens,
            total_tokens=len(session.token_history) + out_tokens,
            cached_tokens=int(len(session.token_history) * step_result["prefill_hit_ratio"])
        ),
        session_id=session.session_id,
        status=step_result["status"],
        ttft_ms=step_result["ttft_ms"],
        prefill_hit_ratio=step_result["prefill_hit_ratio"],
        replica_id=step_result["replica_id"]
    )


@router.post("/v1/agent/execute")
async def execute_agent_step(
    req: AgentExecuteRequest,
    engine: AdaptExecutionEngine = Depends(get_engine)
) -> dict[str, Any]:
    """
    Native agent step execution endpoint with automatic tool pause detection.
    """
    session_id = req.session_id
    if not session_id or session_id not in engine.sessions:
        session = engine.create_session(
            session_id=session_id,
            system_prompt=req.system_prompt or "",
            priority_class=PriorityClass(req.priority_class)
        )
        session_id = session.session_id

    result = await engine.execute_step(
        session_id=session_id,
        prompt=req.prompt,
        max_tokens=req.max_tokens
    )
    return result


@router.post("/v1/agent/resume")
async def resume_agent_tool(
    req: ToolResumeRequest,
    engine: AdaptExecutionEngine = Depends(get_engine)
) -> dict[str, Any]:
    """
    Resume a tool-interrupted agent session after external tool return.
    """
    try:
        result = await engine.resume_tool(
            session_id=req.session_id,
            tool_result=req.tool_result,
            max_tokens=req.max_tokens
        )
        return result
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/v1/cluster/status")
async def get_cluster_status(engine: AdaptExecutionEngine = Depends(get_engine)) -> dict[str, Any]:
    """
    Return active cluster status, worker replica load, and KV cache utilization.
    """
    return engine.get_status()


@router.get("/v1/telemetry/metrics")
async def get_metrics(engine: AdaptExecutionEngine = Depends(get_engine)) -> dict[str, Any]:
    """
    Return aggregate runtime performance metrics (TTFT, KV cache hit ratio, QPS).
    """
    return engine.telemetry.get_summary()


@router.get("/healthz")
@router.get("/livez")
async def health_check(engine: AdaptExecutionEngine = Depends(get_engine)) -> dict[str, Any]:
    """
    Production liveness & readiness probe endpoint.
    """
    return {
        "status": "healthy",
        "service": "adapt-runtime",
        "active_sessions": len(engine.sessions),
        "cluster_replicas": len(engine.backends),
    }


