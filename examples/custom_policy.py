"""
Example demonstrating custom execution policy configuration and load balancing strategies.
"""

import asyncio
from adapt_runtime.config import RuntimeConfig
from adapt_runtime.execution.engine import AdaptExecutionEngine
from adapt_runtime.execution.session import PriorityClass


async def main():
    print("--- Custom Policy & Load Balancer Example ---")

    # Configure adapt-runtime with Adaptive Load Balancer and Agent Survival Evictor
    config = RuntimeConfig(
        num_replicas=3,
        router={
            "policy": "adaptive",
            "prefix_weight": 0.8,
            "queue_weight": 0.2
        },
        cache={
            "eviction_policy": "survival",
            "enable_prefetching": True,
            "system_prompt_pinning": True
        }
    )

    engine = AdaptExecutionEngine(config=config)

    # Launch concurrent sessions to observe load balancing and prefix hit optimization
    sessions = [
        engine.create_session(
            system_prompt="Standard System Prompt for Customer Support Agent " * 20,
            priority_class=PriorityClass.HIGH if i % 2 == 0 else PriorityClass.NORMAL
        )
        for i in range(5)
    ]

    async def run_agent(sess):
        res1 = await engine.execute_step(
            session_id=sess.session_id,
            prompt="Account balance inquiry for customer 10492."
        )
        return res1

    results = await asyncio.gather(*[run_agent(s) for s in sessions])

    for i, res in enumerate(results):
        print(
            f"Session {i} -> Routed to Replica: {res['replica_id']} | "
            f"TTFT: {res['ttft_ms']} ms | Prefill Hit Ratio: {res['prefill_hit_ratio'] * 100:.1f}%"
        )


if __name__ == "__main__":
    asyncio.run(main())
