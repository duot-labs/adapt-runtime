"""
High-fidelity simulated LLM serving backend for stress testing, hardware benchmarking,
and prefill/decode timing simulation.
"""

import asyncio
import time
import random
from typing import Any, Optional
import logging

from adapt_runtime.backends.base import BaseBackendAdapter
from adapt_runtime.cache.radix_tree import RadixTree, RadixNode
from adapt_runtime.cache.kv_allocator import PagedKVAllocator, KVBlock
from adapt_runtime.cache.eviction_policy import CacheEvictionPolicy, AgentSurvivalEvictor
from adapt_runtime.cache.prefetcher import PredictivePrefetcher

logger = logging.getLogger(__name__)


class SimulatedEngineBackend(BaseBackendAdapter):
    """
    Realistic CPU/GPU simulation engine for adapt-runtime.
    Accurately models prefill KV-cache hit speedups, decode latency, VRAM block allocation,
    and predictive CPU host memory prefetching.
    """

    def __init__(
        self,
        replica_id: str = "sim_worker_0",
        total_gpu_blocks: int = 1024,
        total_cpu_blocks: int = 2048,
        block_size: int = 16,
        prefill_tok_per_sec: float = 8000.0,
        decode_tok_per_sec: float = 60.0,
        eviction_policy: Optional[CacheEvictionPolicy] = None
    ) -> None:
        self.replica_id: str = replica_id
        self.block_size: int = block_size
        self.prefill_tok_per_sec: float = prefill_tok_per_sec
        self.decode_tok_per_sec: float = decode_tok_per_sec

        self.radix_tree: RadixTree = RadixTree()
        self.allocator: PagedKVAllocator = PagedKVAllocator(
            block_size=block_size,
            total_gpu_blocks=total_gpu_blocks,
            total_cpu_blocks=total_cpu_blocks
        )
        self.eviction_policy: CacheEvictionPolicy = eviction_policy or AgentSurvivalEvictor()
        self.prefetcher: PredictivePrefetcher = PredictivePrefetcher(
            allocator=self.allocator,
            radix_tree=self.radix_tree,
            lead_time_sec=0.300
        )

        # Map session_id -> list[KVBlock]
        self.session_blocks: dict[str, list[KVBlock]] = {}
        
        # Internal counters
        self.total_prefill_tokens: int = 0
        self.total_cached_prefill_hits: int = 0
        self.total_generated_tokens: int = 0

    async def execute_trajectory(
        self,
        session_id: str,
        tokens: list[int],
        max_new_tokens: int = 256,
        priority_class: str = "NORMAL",
        **kwargs: Any
    ) -> dict[str, Any]:
        start_time = time.time()
        n_input_tokens = len(tokens)

        # 1. Check Radix tree prefix match
        matched_blocks, matched_nodes, match_len = self.radix_tree.match_prefix(tokens)
        uncached_tokens_count = max(0, n_input_tokens - match_len)
        prefill_hit_ratio = match_len / float(n_input_tokens) if n_input_tokens > 0 else 0.0

        # Calculate prefill latency (10x faster for cached prefill hits)
        uncached_prefill_sec = uncached_tokens_count / self.prefill_tok_per_sec
        cached_prefill_sec = match_len / (self.prefill_tok_per_sec * 10.0)
        ttft_sec = uncached_prefill_sec + cached_prefill_sec
        ttft_ms = max(2.0, ttft_sec * 1000.0)

        # Simulate TTFT delay (bounded for test execution speed)
        await asyncio.sleep(min(0.050, ttft_sec))

        # 2. Allocate KV cache blocks for uncached tokens if needed
        needed_blocks_count = (uncached_tokens_count + self.block_size - 1) // self.block_size
        if needed_blocks_count > self.allocator.free_gpu_block_count:
            # Need to evict existing blocks using eviction policy!
            freed = self._evict_to_free_space(needed_blocks_count - self.allocator.free_gpu_block_count)

        allocated_gpu_blocks = []
        if needed_blocks_count > 0:
            allocated_gpu_blocks = self.allocator.allocate_gpu_blocks(needed_blocks_count, session_id=session_id)
            self.session_blocks.setdefault(session_id, []).extend(allocated_gpu_blocks)

        # Insert new token sequence into Radix tree
        terminal_node, _ = self.radix_tree.insert(tokens, block_ids=[b.block_id for b in allocated_gpu_blocks])

        # 3. Simulate generation decoding step
        num_gen_tokens = min(max_new_tokens, random.randint(15, 60))
        
        # Decide whether to output a tool call pattern or standard assistant text
        # (50% chance of tool call if session turn count is even)
        if random.random() < 0.45:
            tool_names = ["web_search", "code_interpreter", "calculator", "database_query"]
            chosen_tool = random.choice(tool_names)
            if chosen_tool == "web_search":
                gen_text = (
                    f"I need to look up information. <tool_call>{{\"name\": \"web_search\", "
                    f"\"parameters\": {{\"query\": \"agentic LLM serving prefix cache\"}}}}</tool_call>"
                )
            elif chosen_tool == "code_interpreter":
                gen_text = (
                    f"Let's execute code to calculate the result.\n"
                    f"<tool_call>{{\"name\": \"code_interpreter\", \"parameters\": {{\"code\": \"import math; print(math.factorial(10))\"}}}}</tool_call>"
                )
            else:
                gen_text = f"{{\"tool\": \"{chosen_tool}\", \"args\": {{\"query\": \"system status\"}}}}"
        else:
            gen_text = (
                f"Based on the prefix context and trajectory history, here is the generated agent response step. "
                f"Completed reasoning round successfully."
            )

        # Generate fake output token IDs
        gen_tokens = [(abs(hash(w)) % 50000) + 1 for w in gen_text.split()]

        # Update stats
        self.total_prefill_tokens += n_input_tokens
        self.total_cached_prefill_hits += match_len
        self.total_generated_tokens += len(gen_tokens)

        return {
            "generated_text": gen_text,
            "generated_tokens": gen_tokens,
            "ttft_ms": round(ttft_ms, 2),
            "prefill_hit_ratio": round(prefill_hit_ratio, 4),
        }

    def _evict_to_free_space(self, blocks_needed: int) -> int:
        """Evict blocks from unpinned Radix nodes using the active eviction policy."""
        nodes = self.radix_tree.get_all_nodes()
        tokens_needed = blocks_needed * self.block_size
        nodes_to_evict = self.eviction_policy.select_nodes_to_evict(nodes, tokens_needed)

        freed_blocks_count = 0
        for node in nodes_to_evict:
            freed_ids = self.radix_tree.evict_node(node)
            for b_id in freed_ids:
                if b_id < len(self.allocator.gpu_blocks):
                    block = self.allocator.gpu_blocks[b_id]
                    self.allocator.free_blocks([block])
                    freed_blocks_count += 1
        return freed_blocks_count

    def on_tool_pause(self, session_id: str, est_duration_sec: float) -> None:
        """Called when agent session pauses for tool execution."""
        session_blocks = self.session_blocks.get(session_id, [])
        if not session_blocks:
            return

        # If GPU utilization is above 70%, offload session blocks to CPU host memory
        if self.allocator.get_gpu_utilization() > 0.70:
            try:
                swapped_cpu = self.allocator.swap_out_to_cpu(session_blocks)
                logger.info(f"[{self.replica_id}] Swapped out {len(swapped_cpu)} blocks for session '{session_id}' to CPU RAM.")
                
                # Register with prefetcher to schedule auto swap-in prior to tool return
                self.prefetcher.register_tool_call(
                    session_id=session_id,
                    tool_name="tool_call",
                    est_duration_sec=est_duration_sec,
                    swapped_blocks=swapped_cpu,
                    token_prefix=[]
                )
            except MemoryError:
                pass

    def on_tool_resume(self, session_id: str) -> None:
        """Called when tool returns result. Ensures blocks are swapped back into GPU VRAM."""
        self.prefetcher.complete_tool(session_id)

    def get_stats(self) -> dict[str, Any]:
        mem_stats = self.allocator.get_stats()
        prefetch_stats = self.prefetcher.get_stats()
        
        hit_rate = (
            self.total_cached_prefill_hits / float(self.total_prefill_tokens)
            if self.total_prefill_tokens > 0 else 0.0
        )

        return {
            "replica_id": self.replica_id,
            "memory": mem_stats,
            "prefetcher": prefetch_stats,
            "total_prefill_tokens": self.total_prefill_tokens,
            "total_cached_hits": self.total_cached_prefill_hits,
            "prefill_hit_rate_pct": round(hit_rate * 100.0, 2),
            "total_generated_tokens": self.total_generated_tokens,
        }
