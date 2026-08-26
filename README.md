# adapt-runtime
A policy-driven execution runtime and prefix-aware serving layer for multi-round, tool-interrupted agentic LLM workloads.

`adapt-runtime` is an open-source execution and inference runtime engineered specifically to eliminate the compute and memory bottlenecks of **multi-round, tool-interrupted agentic workflows**. 

While traditional LLM serving engines (like baseline vLLM or SGLang) are optimized for static chat completions or single-turn generation, they handle agentic loops reactively—treating transient tool pauses with standard recency-based (LRU) cache eviction. This forces expensive, redundant re-computation of large system prompts and tool schemas on every successive agent step.

`adapt-runtime` bridges the semantic gap between high-level agent frameworks and low-level serving engines by introducing a dedicated runtime layer focused on three core pillars:

* **Stateful KV-Cache Management:** Implements survival-based eviction and pre-fetch policies that preserve agent contexts across asynchronous tool calls without fracturing GPU VRAM.
* **Prefix-Aware Request Routing & Scheduling:** Dynamically routes multi-turn agent execution trajectories back to worker replicas that already maintain warm prefix state in memory.
* **Agentic Workload Simulation & Telemetry:** Features a built-in evaluation harness that stresses serving infrastructure under bursty, multi-step tool-use traces, measuring tail latency (p95/p99 TTFT) and effective concurrency limits.

---

## Architecture At-A-Glance

```text
[ Agentic Framework / Tool Loop ]
              │  (Stateful Trajectories & Tool Results)
              ▼
    ┌───────────────────┐
    │  adapt-runtime    │ ◄── [ Prefix-Aware Scheduler & Cache Manager ]
    └───────────────────┘
              │  (Optimized Prefill / KV Reuse)
              ▼
[ Underlying Engine (vLLM / SGLang / TensorRT-LLM) ]
