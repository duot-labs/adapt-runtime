# adapt-runtime

A policy-driven execution runtime and prefix-aware serving layer engineered specifically to eliminate compute and memory bottlenecks in **multi-round, tool-interrupted agentic LLM workloads**.

`adapt-runtime` bridges the semantic gap between high-level agent frameworks (LangChain, AutoGen, CrewAI, LlamaIndex) and low-level serving engines (vLLM, SGLang, TensorRT-LLM) by introducing stateful KV-cache survival policies, prefix locality request routing, tool pause lifecycle handling, and predictive context prefetching.

---

## Architecture Overview

```text
┌─────────────────────────────────────────────────────────────────────────────────┐
│                          Agentic Workload / Framework                           │
└────────────────────────────────────────┬────────────────────────────────────────┘
                                         │  OpenAI REST / Native Async API / CLI
                                         ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              adapt-runtime Serving Layer                        │
│                 (FastAPI REST Server & Cluster Controller)                      │
└────────────────────────────────────────┬────────────────────────────────────────┘
                                         │
                                         ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                             Adapt Execution Engine                              │
│                                                                                 │
│  ┌───────────────────────┐  ┌──────────────────────┐  ┌──────────────────────┐  │
│  │   Tool Interrupter    │  │ Prefix-Aware Router  │  │  Stateful Cache Mgr  │  │
│  │ (Pause/Resume/Parser) │  │  (Locality/Load-Bal) │  │(Radix/Survival/Evict)│  │
│  └───────────────────────┘  └──────────────────────┘  └──────────────────────┘  │
│                                                                                 │
│  ┌───────────────────────────────────────────────────────────────────────────┐  │
│  │                     Predictive KV-Cache Prefetcher                        │  │
│  └───────────────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────┬────────────────────────────────────────┘
                                         │  Worker Engine Adapters
                 ┌───────────────────────┼───────────────────────┐
                 ▼                       ▼                       ▼
      ┌────────────────────┐   ┌───────────────────┐   ┌───────────────────┐
      │  Simulated Backend │   │   vLLM Adapter    │   │  SGLang Adapter   │
      │ (Stress & Bench)   │   │  (vLLM Engine)    │   │ (RadixAttention)  │
      └────────────────────┘   └───────────────────┘   └───────────────────┘
```

---

## Core Pillars & Key Features

### 1. Stateful KV-Cache Management & Agent Survival Eviction
* **Radix Tree Prefix Index (`RadixTree`):** Maintains a multi-tenant token prefix trie across worker replicas to index system prompts, tool schemas, and conversation histories with sub-linear lookup and block sharing.
* **Agent Survival Eviction (`AgentSurvivalEvictor`):** Replaces naive LRU cache eviction with a survival score calculation based on node type (pinning system prompts and schemas), priority tier (`REALTIME`, `HIGH`, `NORMAL`, `LOW`), reference counts, and estimated tool return times.
* **Paged KV Memory Allocator (`PagedKVAllocator`):** Simulates physical GPU VRAM page block allocation and host CPU RAM swap space with precise utilization tracking.

### 2. Predictive Host-to-Device Cache Prefetcher (`PredictivePrefetcher`)
* When an agent turn triggers an asynchronous tool call (e.g. web search or code interpreter), inactive KV blocks may be offloaded to CPU host memory to free GPU VRAM.
* The prefetcher monitors pending tool return estimates and automatically initiates host-to-device transfers to re-warm VRAM blocks prior to tool completion, eliminating TTFT latency spikes on turn resumption.

### 3. Prefix-Aware Request Routing & Load Balancing (`PrefixAwareRouter`)
* Tracks token prefix warmth and replica queue depths across $N$ worker instances.
* Configurable routing policies:
  * `PrefixLocalityPolicy`: Route strictly to the worker replica holding the longest warm matching prefix.
  * `WeightedLocalityPolicy`: Balance prefix match ratio ($\alpha$) against worker active queue load ($\beta$).
  * `SessionStickyPolicy`: Bind multi-turn session trajectories to warm worker replicas.
  * `AdaptiveLoadBalancedPolicy`: Fallback to least-loaded workers when primary warm replicas experience queue congestion.

### 4. Tool Pause Lifecycle Interrupter (`ToolInterrupter`)
* Parses model output generation streams for tool call syntax (JSON format, XML `<tool_call>` tags, ReAct Action blocks).
* Gracefully pauses decoding slots, registers pending tool execution callbacks, and formats tool execution outputs upon completion.

### 5. Benchmark Harness & Hardware Simulator (`BenchmarkHarness`)
* Built-in synthetic workload generator (`AgentTraceSimulator`) that models realistic multi-round agent traces (bursty arrivals, tool latency distributions, variable system prompt lengths).
* Side-by-side evaluation harness comparing `adapt-runtime` against standard baseline serving engines, measuring TTFT p50/p95/p99, KV prefill hit ratios, wall-clock duration, and QPS throughput.

---

## Installation

### Prerequisites
* Python 3.10+
* `pip`

```bash
git clone https://github.com/Ritabanm/adapt-runtime.git
cd adapt-runtime
pip install -e .
```

To install development dependencies (pytest, httpx):
```bash
pip install -e ".[dev]"
```

---

## Quickstart Usage

### Python Async API

```python
import asyncio
from adapt_runtime import AdaptExecutionEngine, RuntimeConfig
from adapt_runtime.execution.session import PriorityClass

async def main():
    # 1. Initialize engine
    engine = AdaptExecutionEngine()

    # 2. Create stateful agent session
    session = engine.create_session(
        system_prompt="You are an enterprise research agent with search capabilities.",
        priority_class=PriorityClass.HIGH
    )

    # 3. Turn 1: User prompt
    res1 = await engine.execute_step(
        session_id=session.session_id,
        prompt="Search for recent developments in KV-cache prefix sharing."
    )
    print(f"Turn 1 Status: {res1['status']} | TTFT: {res1['ttft_ms']} ms")

    # 4. Handle tool pause & resume
    if res1["status"] == "TOOL_PAUSED":
        tool_call = res1["tool_call"]
        print(f"Tool Intercepted: {tool_call['tool_name']}")

        # Submit external tool output
        res2 = await engine.resume_tool(
            session_id=session.session_id,
            tool_result="[Search Output]: adapt-runtime optimizes multi-turn agent serving."
        )
        print(f"Turn 2 Response: {res2['text']}")
        print(f"Turn 2 TTFT: {res2['ttft_ms']} ms | Prefill Cache Hit: {res2['prefill_hit_ratio']*100:.1f}%")

if __name__ == "__main__":
    asyncio.run(main())
```

---

## REST Server & CLI Commands

### 1. Launch REST Server

Start the OpenAI-compatible REST server:

```bash
adapt-runtime serve --port 8000 --replicas 2 --policy weighted_locality --eviction survival
```

#### API Endpoints
* `POST /v1/chat/completions`: OpenAI-compatible completion endpoint supporting stateful prefix reuse.
* `POST /v1/agent/execute`: Execute turn step with tool call interruption detection.
* `POST /v1/agent/resume`: Resume tool-paused agent trajectory with tool output.
* `GET /v1/cluster/status`: Cluster health, active requests, and VRAM utilization stats.
* `GET /v1/telemetry/metrics`: Aggregate performance metrics (TTFT p50/p95/p99, prefill hit rate).

### 2. Run Stress Test Benchmark

Run side-by-side benchmark comparing `adapt-runtime` against baseline LRU serving:

```bash
adapt-runtime benchmark --num-sessions 12 --turns 4 --prompt-len 2048 --concurrency 4
```

Example visual terminal output:

```text
              ⚡ adapt-runtime Benchmark Performance Comparison ⚡              
┏━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┓
┃                   ┃  Baseline Serving ┃     adapt-runtime ┃    Improvement / ┃
┃ Metric            ┃             (LRU) ┃    (Prefix-Aware) ┃            Delta ┃
┡━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━┩
│ KV-Cache Prefill  │             86.0% │             89.9% │            +3.9% │
│ Hit Rate          │                   │                   │                  │
│ p50 TTFT Latency  │           23.6 ms │           22.9 ms │     1.03x faster │
│ p95 TTFT Latency  │          191.8 ms │          191.8 ms │     1.00x faster │
│ p99 TTFT Latency  │          202.0 ms │          195.5 ms │     1.03x faster │
│ Total Wall-Clock  │            0.95 s │            0.90 s │     0.05 s saved │
│ Workload QPS      │       61.26 req/s │       64.13 req/s │    4.7% QPS gain │
└───────────────────┴───────────────────┴───────────────────┴──────────────────┘
```

---

## Configuration Settings

`adapt-runtime` can be configured programmatically or via environment variables (prefixed with `ADAPT_`):

| Environment Variable | Config Property | Default | Description |
| :--- | :--- | :--- | :--- |
| `ADAPT_CACHE__BLOCK_SIZE` | `cache.block_size` | `16` | Token count per physical KV page block |
| `ADAPT_CACHE__TOTAL_GPU_BLOCKS` | `cache.total_gpu_blocks` | `1024` | Total VRAM page blocks per worker |
| `ADAPT_CACHE__EVICTION_POLICY` | `cache.eviction_policy` | `"survival"` | Policy: `survival`, `lru`, `lfu`, `fifo` |
| `ADAPT_CACHE__ENABLE_PREFETCHING` | `cache.enable_prefetching` | `True` | Enable predictive CPU-to-GPU cache staging |
| `ADAPT_ROUTER__POLICY` | `router.policy` | `"weighted_locality"` | Router algorithm: `prefix_locality`, `weighted_locality`, `session_sticky`, `adaptive` |
| `ADAPT_ROUTER__PREFIX_WEIGHT` | `router.prefix_weight` | `0.7` | Weight for prefix hit ratio in routing |
| `ADAPT_SERVER__PORT` | `server.port` | `8000` | Server listening port |

---

## Running Tests

Execute the pytest suite:

```bash
pytest tests/ -v
```

---

## Repository Structure

```text
adapt-runtime/
├── adapt_runtime/
│   ├── cache/                  # Stateful KV-cache & eviction policies
│   │   ├── radix_tree.py       # Thread-safe Radix Tree prefix index
│   │   ├── kv_allocator.py     # Paged KV block allocator & CPU swap tier
│   │   ├── eviction_policy.py  # AgentSurvivalEvictor & LRU/LFU/FIFO baselines
│   │   └── prefetcher.py       # Predictive host-to-device prefetcher
│   ├── router/                 # Prefix-aware request routing
│   │   ├── prefix_router.py    # Cluster topology & prefix match tracker
│   │   └── load_balancer.py    # Locality & load balanced routing algorithms
│   ├── execution/              # Runtime execution & tool interrupter
│   │   ├── engine.py           # Core AdaptExecutionEngine
│   │   ├── session.py          # AgentSession trajectory container
│   │   ├── policy.py           # Execution policies & SLA targets
│   │   └── tool_interrupter.py # Stream parser & tool pause lifecycle
│   ├── backends/               # LLM serving worker adapters
│   │   ├── base.py             # Abstract BaseBackendAdapter
│   │   ├── simulated.py        # High-fidelity hardware simulation engine
│   │   ├── vllm_adapter.py     # vLLM engine integration adapter
│   │   └── sglang_adapter.py   # SGLang RadixAttention adapter
│   ├── simulator/              # Workload simulation & harness
│   │   ├── trace_generator.py  # Synthetic agent workload trace generator
│   │   └── harness.py          # Side-by-side benchmark stress tester
│   ├── telemetry/              # System metrics & Rich console reporter
│   ├── server/                 # FastAPI REST server & OpenAI compatible endpoints
│   └── cli/                    # Typer command line interface
├── tests/                      # Full unit & integration test suite
├── examples/                   # Quickstart scripts & custom policy demos
├── pyproject.toml
└── README.md
```

---

## License

`adapt-runtime` is open-source software licensed under the [Apache-2.0 License](LICENSE).
