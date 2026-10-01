"""
Benchmark script running real GPU evaluation comparing adapt-runtime vs baseline
against live vLLM worker replicas on A100 / GPU servers.
"""

import argparse
import asyncio
import json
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
        help="Single vLLM completion API endpoint URL (default: http://localhost:8000/v1/completions)",
    )
    parser.add_argument(
        "--endpoints",
        type=str,
        default=os.getenv("VLLM_ENDPOINTS", None),
        help="Comma-separated vLLM endpoints for multi-replica cluster routing (e.g. http://localhost:8000/v1/completions,http://localhost:8001/v1/completions)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
        help="Model identifier served by vLLM (default: Qwen/Qwen2.5-7B-Instruct)",
    )
    parser.add_argument(
        "--trace-file",
        type=str,
        default=None,
        help="Path to real-world trace dataset (e.g. data/traces/swebench_traces.jsonl)",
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
    parser.add_argument(
        "--num-replicas",
        type=int,
        default=1,
        help="Number of worker engine replicas in cluster (default: 1)",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="File path to save JSON benchmark output metrics (default: None)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Execute verification dry-run using local simulation engine",
    )
    args = parser.parse_args()

    # Parse endpoints list
    if args.endpoints:
        endpoint_list = [ep.strip() for ep in args.endpoints.split(",") if ep.strip()]
    else:
        endpoint_list = [args.endpoint]

    num_replicas = max(args.num_replicas, len(endpoint_list))

    mode_str = "DRY-RUN (Simulated Validation)" if args.dry_run else f"LIVE GPU ({', '.join(endpoint_list)})"
    trace_info = args.trace_file if args.trace_file else f"Synthetic ({args.num_sessions} sessions, {args.turns} turns)"
    
    print("=" * 70)
    print("🚀 Launching adapt-runtime Production Benchmark Suite")
    print(f"   Execution Mode:   {mode_str}")
    print(f"   Target Model:     {args.model}")
    print(f"   Cluster Replicas: {num_replicas} (Endpoints: {len(endpoint_list)})")
    print(f"   Trace Workload:   {trace_info}")
    print(f"   Concurrency:      {args.concurrency}")
    if args.output_json:
        print(f"   Output JSON:      {args.output_json}")
    print("=" * 70)

    if args.dry_run:
        harness = BenchmarkHarness(num_replicas=num_replicas)
    else:
        # Factory connecting adapt-runtime worker replicas to the live vLLM servers
        def vllm_factory(replica_id: str):
            idx = int(replica_id.split("_")[-1]) if "_" in replica_id and replica_id.split("_")[-1].isdigit() else 0
            ep_url = endpoint_list[idx % len(endpoint_list)]
            return vLLMBackendAdapter(
                replica_id=replica_id,
                endpoint_url=ep_url,
                model_name=args.model,
            )

        harness = BenchmarkHarness(num_replicas=num_replicas, backend_factory=vllm_factory)

    results = await harness.run_benchmark(
        num_sessions=args.num_sessions,
        turns_per_session=args.turns,
        system_prompt_length_toks=args.prompt_len,
        concurrency=args.concurrency,
        trace_file=args.trace_file,
    )

    print("\n✅ Benchmark execution complete! Summary:")
    print(f"   Prefix Cache Hit Rate: {results['adapt_runtime']['hit_ratio_pct']}% (Baseline: {results['baseline']['hit_ratio_pct']}%)")
    print(f"   Hit Rate Delta:        +{results['hit_rate_improvement_pct']}%")
    print(f"   p95 TTFT Latency:      {results['adapt_runtime']['ttft_p95']} ms (Baseline: {results['baseline']['ttft_p95']} ms)")
    print(f"   p95 TTFT Speedup:      {results['p95_ttft_speedup']}x")

    if args.output_json:
        out_dir = os.path.dirname(os.path.abspath(args.output_json))
        os.makedirs(out_dir, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"   Saved empirical metrics to: {args.output_json}")


if __name__ == "__main__":
    asyncio.run(main())
