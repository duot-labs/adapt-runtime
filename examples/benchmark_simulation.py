"""
Example script running full benchmark simulation comparing adapt-runtime vs baseline engines.
"""

import asyncio
from adapt_runtime.simulator.harness import BenchmarkHarness


async def main():
    print("Launching adapt-runtime Benchmark Suite...")
    harness = BenchmarkHarness(num_replicas=2)
    results = await harness.run_benchmark(
        num_sessions=10,
        turns_per_session=4,
        system_prompt_length_toks=2048,
        concurrency=4
    )
    print("Benchmark complete!")


if __name__ == "__main__":
    asyncio.run(main())
