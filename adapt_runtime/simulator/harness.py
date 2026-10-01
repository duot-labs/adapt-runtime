"""
Benchmark harness for side-by-side evaluation of adapt-runtime vs baseline LLM serving engines.
"""

import asyncio
import time
import numpy as np
from typing import Any, Optional, Callable
import logging

from adapt_runtime.config import RuntimeConfig
from adapt_runtime.execution.engine import AdaptExecutionEngine
from adapt_runtime.execution.session import PriorityClass, SessionStatus
from adapt_runtime.simulator.trace_generator import AgentTraceSimulator, SyntheticSessionTrace
from adapt_runtime.telemetry.reporter import ConsoleReporter
from adapt_runtime.backends.base import BaseBackendAdapter

logger = logging.getLogger(__name__)


class BenchmarkHarness:
    """
    Stress test evaluation suite running concurrent multi-round agent traces against
    adapt-runtime (prefix-aware) vs standard baseline serving configurations.
    """

    def __init__(
        self,
        num_replicas: int = 2,
        backend_factory: Optional[Callable[[str], BaseBackendAdapter]] = None,
    ) -> None:
        self.num_replicas: int = num_replicas
        self.simulator: AgentTraceSimulator = AgentTraceSimulator()
        self.backend_factory = backend_factory

    async def run_benchmark(
        self,
        num_sessions: int = 12,
        turns_per_session: int = 4,
        system_prompt_length_toks: int = 2048,
        concurrency: int = 4,
        traces: Optional[list[SyntheticSessionTrace]] = None,
        trace_file: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Run side-by-side benchmark comparison.
        """
        if trace_file is not None:
            traces = self.simulator.load_traces_from_jsonl(trace_file, max_sessions=num_sessions)
            num_sessions = len(traces)
            turns_per_session = max(len(t.turns) for t in traces) if traces else turns_per_session
        elif traces is not None:
            num_sessions = len(traces)
            turns_per_session = max(len(t.turns) for t in traces) if traces else turns_per_session
        else:
            traces = self.simulator.generate_trace_batch(
                num_sessions=num_sessions,
                turns_per_session=turns_per_session,
                system_prompt_length_toks=system_prompt_length_toks
            )

        logger.info(f"Starting Benchmark Run: {num_sessions} sessions, {turns_per_session} turns/session.")

        # 1. Run adapt-runtime (Prefix-Aware + Survival Eviction + Prefetching)
        logger.info("--> Running Configuration: adapt-runtime (Prefix-Aware)")
        adapt_cfg = RuntimeConfig(
            num_replicas=self.num_replicas,
            router={"policy": "weighted_locality"},
            cache={"eviction_policy": "survival", "enable_prefetching": True}
        )
        adapt_backends = (
            {f"worker_{i}": self.backend_factory(f"worker_{i}") for i in range(self.num_replicas)}
            if self.backend_factory else None
        )
        adapt_engine = AdaptExecutionEngine(config=adapt_cfg, backend_adapters=adapt_backends)
        adapt_metrics = await self._execute_trace_batch(adapt_engine, traces, concurrency=concurrency)

        # 2. Run Baseline (LRU Eviction + Random Routing + No Prefetching)
        logger.info("--> Running Configuration: Baseline Serving (LRU + Random Routing)")
        baseline_cfg = RuntimeConfig(
            num_replicas=self.num_replicas,
            router={"policy": "weighted_locality", "prefix_weight": 0.0, "queue_weight": 1.0},
            cache={"eviction_policy": "lru", "enable_prefetching": False}
        )
        baseline_backends = (
            {f"worker_{i}": self.backend_factory(f"worker_{i}") for i in range(self.num_replicas)}
            if self.backend_factory else None
        )
        baseline_engine = AdaptExecutionEngine(config=baseline_cfg, backend_adapters=baseline_backends)
        baseline_metrics = await self._execute_trace_batch(baseline_engine, traces, concurrency=concurrency)

        # Calculate speedup improvements
        ttft_speedup = (
            baseline_metrics["ttft_p95"] / adapt_metrics["ttft_p95"]
            if adapt_metrics["ttft_p95"] > 0 else 1.0
        )
        hit_rate_improvement = adapt_metrics["hit_ratio_pct"] - baseline_metrics["hit_ratio_pct"]

        results = {
            "num_sessions": num_sessions,
            "turns_per_session": turns_per_session,
            "concurrency": concurrency,
            "adapt_runtime": adapt_metrics,
            "baseline": baseline_metrics,
            "p95_ttft_speedup": round(ttft_speedup, 2),
            "hit_rate_improvement_pct": round(hit_rate_improvement, 2),
        }

        # Print visual summary table
        ConsoleReporter.print_benchmark_summary(results)

        return results

    async def _execute_trace_batch(
        self,
        engine: AdaptExecutionEngine,
        traces: list[SyntheticSessionTrace],
        concurrency: int = 4
    ) -> dict[str, Any]:
        start_wall_time = time.time()
        semaphore = asyncio.Semaphore(concurrency)

        async def worker(trace: SyntheticSessionTrace) -> list[dict]:
            async with semaphore:
                session = engine.create_session(
                    system_prompt=trace.system_prompt,
                    session_id=trace.session_id,
                    priority_class=PriorityClass(trace.priority_class)
                )
                turn_results = []
                for turn in trace.turns:
                    # Execute user turn step
                    res = await engine.execute_step(
                        session_id=session.session_id,
                        prompt=turn.user_prompt
                    )
                    turn_results.append(res)

                    # If tool pause returned or scheduled in trace, simulate realistic tool delay and resume
                    has_tool_pause = (res.get("status") == "TOOL_PAUSED") or (turn.est_tool_name is not None)
                    if has_tool_pause:
                        tool_delay = max(0.1, turn.est_tool_delay_sec)
                        if session.status != SessionStatus.TOOL_PAUSED:
                            session.set_tool_paused(
                                tool_name=turn.est_tool_name or "tool",
                                tool_args={},
                                est_duration_sec=tool_delay
                            )
                        # Notify backend pause state if not already paused
                        if session.bound_replica_id and session.bound_replica_id in engine.backends:
                            engine.backends[session.bound_replica_id].on_tool_pause(session.session_id, tool_delay)
                        
                        await asyncio.sleep(tool_delay)
                        
                        resume_res = await engine.resume_tool(
                            session_id=session.session_id,
                            tool_result=f"Execution output: verified results for {turn.est_tool_name or 'tool'}."
                        )
                        turn_results.append(resume_res)

                return turn_results

        tasks = [worker(tr) for tr in traces]
        all_results = await asyncio.gather(*tasks)
        total_wall_time = time.time() - start_wall_time

        # Flatten results and compute metrics
        flat_results = [r for sublist in all_results for r in sublist]
        ttfts = [r["ttft_ms"] for r in flat_results]
        hit_ratios = [r["prefill_hit_ratio"] for r in flat_results]

        avg_hit_ratio = float(np.mean(hit_ratios)) * 100.0 if hit_ratios else 0.0

        return {
            "wall_clock_sec": round(total_wall_time, 2),
            "total_turns": len(flat_results),
            "ttft_mean": round(float(np.mean(ttfts)), 2) if ttfts else 0.0,
            "ttft_p50": round(float(np.percentile(ttfts, 50)), 2) if ttfts else 0.0,
            "ttft_p95": round(float(np.percentile(ttfts, 95)), 2) if ttfts else 0.0,
            "ttft_p99": round(float(np.percentile(ttfts, 99)), 2) if ttfts else 0.0,
            "hit_ratio_pct": round(avg_hit_ratio, 2),
            "throughput_qps": round(len(flat_results) / max(0.001, total_wall_time), 2),
            "ttft_samples": [round(float(x), 2) for x in ttfts],
        }
