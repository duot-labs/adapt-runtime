"""
Benchmark script running real GPU evaluation comparing adapt-runtime vs baseline
against live vLLM worker replicas on H100 / GPU servers.
"""

import argparse
import asyncio
import os
import sys

# Ensure local repository root is prioritized over installed packages
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from adapt_runtime.simulator.harness import BenchmarkHarness
from adapt_runtime.backends.vllm_adapter import vLLMBackendAdapter


async def main():
    parser = argparse.ArgumentParser(
        description="Run real GPU benchmark comparing adapt-runtime vs baseline serving on vLLM."
    )
    parser.add_argument(
        "--endpoint",
        type=str,
        default=os.getenv("VLLM_ENDPOINT", "http://localhost:8000/v1/completions"),
        help="vLLM completion API endpoint URL (default: http://localhost:8000/v1/completions)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
        help="Model identifier served by vLLM (default: Qwen/Qwen2.5-7B-Instruct)",
    )
    parser.add_argument(
        "--num-sessions",
        type=int,
        default=8,
        help="Number of concurrent multi-turn agent sessions (default: 8)",
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=3,
        help="Number of turns per agent session (default: 3)",
    )
    parser.add_argument(
        "--prompt-len",
        type=int,
        default=1024,
        help="Length of shared prefix / system prompt in pseudo-tokens (default: 1024)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Maximum concurrent in-flight sessions (default: 2)",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("🚀 Launching adapt-runtime Real GPU Benchmark Suite")
    print(f"   Target Endpoint: {args.endpoint}")
    print(f"   Target Model:    {args.model}")
    print(f"   Workload:        {args.num_sessions} sessions, {args.turns} turns/session")
    print(f"   Concurrency:     {args.concurrency}")
    print("=" * 70)

    # Factory connecting adapt-runtime worker replicas to the live vLLM server
    def vllm_factory(replica_id: str):
        return vLLMBackendAdapter(
            replica_id=replica_id,
            endpoint_url=args.endpoint,
            model_name=args.model,
        )

    harness = BenchmarkHarness(num_replicas=1, backend_factory=vllm_factory)

    results = await harness.run_benchmark(
        num_sessions=args.num_sessions,
        turns_per_session=args.turns,
        system_prompt_length_toks=args.prompt_len,
        concurrency=args.concurrency,
    )

    print("\n✅ Real GPU Benchmark complete! Raw results:")
    print(f"   Prefix Hit Rate Improvement: +{results['hit_rate_improvement_pct']}%")
    print(f"   p95 TTFT Speedup:            {results['p95_ttft_speedup']}x")


if __name__ == "__main__":
    asyncio.run(main())
