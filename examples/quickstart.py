"""
Quickstart Example: Running multi-round tool-interrupted agent sessions with adapt-runtime.
"""

import asyncio
from adapt_runtime.execution.engine import AdaptExecutionEngine
from adapt_runtime.execution.session import PriorityClass


async def main():
    print("--- adapt-runtime Quickstart Demo ---")
    
    # 1. Initialize execution engine
    engine = AdaptExecutionEngine()

    # 2. Create stateful agent session with system prompt & tool schema
    system_prompt = (
        "You are an AI research assistant with access to web search tools. "
        "System Schema: search(query: string) -> string."
    )
    session = engine.create_session(
        system_prompt=system_prompt,
        priority_class=PriorityClass.HIGH
    )

    print(f"Created AgentSession: {session.session_id}")

    # 3. Turn 1: User prompt triggering a tool call
    print("\n--- Turn 1: User Prompt ---")
    turn1_res = await engine.execute_step(
        session_id=session.session_id,
        prompt="Search for latest papers on KV cache prefix sharing in LLM serving."
    )
    
    print(f"Status: {turn1_res['status']}")
    print(f"Model Output:\n{turn1_res['text']}")
    print(f"TTFT Latency: {turn1_res['ttft_ms']} ms | Prefill Hit Ratio: {turn1_res['prefill_hit_ratio'] * 100:.1f}%")

    if turn1_res["status"] == "TOOL_PAUSED":
        tool_call = turn1_res["tool_call"]
        print(f"\n⚡ Tool Call Intercepted! Tool: {tool_call['tool_name']} | Args: {tool_call['tool_args']}")

        # 4. Turn 2: Simulate external tool execution and submit result to resume
        print("\n--- Resuming Trajectory with Tool Output ---")
        tool_output = "Paper 1: adapt-runtime: Prefix-aware LLM serving (2026). Paper 2: RadixAttention (SGLang)."
        
        turn2_res = await engine.resume_tool(
            session_id=session.session_id,
            tool_result=tool_output
        )

        print(f"Status: {turn2_res['status']}")
        print(f"Model Output after Resume:\n{turn2_res['text']}")
        print(f"TTFT Latency: {turn2_res['ttft_ms']} ms | Prefill Hit Ratio: {turn2_res['prefill_hit_ratio'] * 100:.1f}%")

    # 5. Diagnostic status
    print("\n--- Runtime Cluster Status ---")
    status = engine.get_status()
    print(f"Active Sessions: {status['active_sessions']}")
    print(f"Telemetry TTFT mean: {status['telemetry']['ttft_ms']['mean']} ms")


if __name__ == "__main__":
    asyncio.run(main())
