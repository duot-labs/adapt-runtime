"""
Unit tests for trace simulator and benchmark harness.
"""

import pytest
from adapt_runtime.simulator.trace_generator import AgentTraceSimulator
from adapt_runtime.simulator.harness import BenchmarkHarness


def test_trace_generator():
    sim = AgentTraceSimulator(seed=123)
    traces = sim.generate_trace_batch(num_sessions=3, turns_per_session=2)
    assert len(traces) == 3
    assert len(traces[0].turns) == 2


@pytest.mark.asyncio
async def test_benchmark_harness():
    harness = BenchmarkHarness(num_replicas=2)
    results = await harness.run_benchmark(
        num_sessions=2,
        turns_per_session=2,
        system_prompt_length_toks=256,
        concurrency=2
    )

    assert "adapt_runtime" in results
    assert "baseline" in results
    assert results["adapt_runtime"]["total_turns"] >= 4
