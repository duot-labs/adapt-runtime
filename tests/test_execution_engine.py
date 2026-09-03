"""
Unit tests for AdaptExecutionEngine step and tool pause/resume execution.
"""

import pytest
from adapt_runtime.execution.engine import AdaptExecutionEngine
from adapt_runtime.execution.session import SessionStatus, PriorityClass


@pytest.mark.asyncio
async def test_engine_session_lifecycle():
    engine = AdaptExecutionEngine()
    session = engine.create_session(
        system_prompt="System Prompt Test",
        priority_class=PriorityClass.HIGH
    )
    assert session.status == SessionStatus.ACTIVE
    assert session.priority_class == PriorityClass.HIGH

    # Step 1
    res1 = await engine.execute_step(session_id=session.session_id, prompt="Hello agent.")
    assert "text" in res1
    assert "ttft_ms" in res1
    assert "replica_id" in res1

    # Check status endpoint
    status = engine.get_status()
    assert status["active_sessions"] == 1
    assert len(status["cluster"]) > 0


@pytest.mark.asyncio
async def test_engine_tool_resume():
    engine = AdaptExecutionEngine()
    session = engine.create_session(system_prompt="Agent System")

    # Manually pause session for tool
    session.set_tool_paused("web_search", {"query": "test"}, est_duration_sec=1.0)
    assert session.status == SessionStatus.TOOL_PAUSED

    # Resume tool execution
    res = await engine.resume_tool(
        session_id=session.session_id,
        tool_result="Search Result: Success"
    )
    assert res["session_id"] == session.session_id
    assert session.turns_count == 1
