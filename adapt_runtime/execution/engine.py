"""
Core AdaptExecutionEngine coordinating prefix routing, stateful cache management,
tool pause/resume lifecycles, and worker backend execution.
"""

import asyncio
import time
from typing import Optional, AsyncGenerator, Any
import logging

from adapt_runtime.config import RuntimeConfig, default_config
from adapt_runtime.execution.session import AgentSession, SessionStatus, PriorityClass
from adapt_runtime.execution.policy import ExecutionPolicy
from adapt_runtime.execution.tool_interrupter import ToolInterrupter, ToolCallEvent
from adapt_runtime.router.prefix_router import PrefixAwareRouter, ReplicaState
from adapt_runtime.router.load_balancer import (
    RoutingPolicy,
    PrefixLocalityPolicy,
    WeightedLocalityPolicy,
    SessionStickyPolicy,
    AdaptiveLoadBalancedPolicy,
)
from adapt_runtime.cache.radix_tree import RadixTree, RadixNode
from adapt_runtime.cache.kv_allocator import PagedKVAllocator
from adapt_runtime.cache.eviction_policy import (
    AgentSurvivalEvictor,
    LRUEvictor,
    LFUEvictor,
    FIFOEvictor,
    CacheEvictionPolicy,
)
from adapt_runtime.cache.prefetcher import PredictivePrefetcher
from adapt_runtime.backends.base import BaseBackendAdapter
from adapt_runtime.backends.simulated import SimulatedEngineBackend
from adapt_runtime.telemetry.metrics import RuntimeTelemetry

logger = logging.getLogger(__name__)


class AdaptExecutionEngine:
    """
    Main runtime execution engine for multi-round, tool-interrupted agentic workloads.
    """

    def __init__(
        self,
        config: Optional[RuntimeConfig] = None,
        backend_adapters: Optional[dict[str, BaseBackendAdapter]] = None
    ) -> None:
        self.config: RuntimeConfig = config or default_config
        self.router: PrefixAwareRouter = PrefixAwareRouter()
        self.tool_interrupter: ToolInterrupter = ToolInterrupter()
        self.telemetry: RuntimeTelemetry = RuntimeTelemetry()
        self.sessions: dict[str, AgentSession] = {}

        # Setup routing policy based on configuration
        self.routing_policy: RoutingPolicy = self._init_routing_policy(self.config.router.policy)
        self.eviction_policy: CacheEvictionPolicy = self._init_eviction_policy(self.config.cache.eviction_policy)

        # Worker backends map: replica_id -> BaseBackendAdapter
        self.backends: dict[str, BaseBackendAdapter] = backend_adapters or {}

        # If no backends were passed, initialize default simulated worker replicas
        if not self.backends:
            for i in range(self.config.num_replicas):
                r_id = f"worker_{i}"
                simulated_backend = SimulatedEngineBackend(
                    replica_id=r_id,
                    total_gpu_blocks=self.config.cache.total_gpu_blocks,
                    total_cpu_blocks=self.config.cache.total_cpu_blocks,
                    block_size=self.config.cache.block_size,
                    eviction_policy=self.eviction_policy,
                )
                self.backends[r_id] = simulated_backend
                self.router.add_replica(
                    replica_id=r_id,
                    host="127.0.0.1",
                    port=8000 + i,
                    total_gpu_blocks=self.config.cache.total_gpu_blocks
                )
        else:
            for i, r_id in enumerate(self.backends.keys()):
                self.router.add_replica(
                    replica_id=r_id,
                    host="127.0.0.1",
                    port=8000 + i,
                    total_gpu_blocks=self.config.cache.total_gpu_blocks
                )

    def _init_routing_policy(self, name: str) -> RoutingPolicy:
        if name == "prefix_locality":
            return PrefixLocalityPolicy()
        elif name == "weighted_locality":
            return WeightedLocalityPolicy(
                prefix_weight=self.config.router.prefix_weight,
                queue_weight=self.config.router.queue_weight
            )
        elif name == "session_sticky":
            return SessionStickyPolicy()
        elif name == "adaptive":
            return AdaptiveLoadBalancedPolicy()
        return WeightedLocalityPolicy()

    def _init_eviction_policy(self, name: str) -> CacheEvictionPolicy:
        if name == "survival":
            return AgentSurvivalEvictor()
        elif name == "lru":
            return LRUEvictor()
        elif name == "lfu":
            return LFUEvictor()
        elif name == "fifo":
            return FIFOEvictor()
        return AgentSurvivalEvictor()

    def create_session(
        self,
        system_prompt: str = "",
        session_id: Optional[str] = None,
        priority_class: PriorityClass = PriorityClass.NORMAL,
        metadata: Optional[dict[str, Any]] = None
    ) -> AgentSession:
        """Create a new stateful agent session."""
        session = AgentSession(
            session_id=session_id,
            system_prompt=system_prompt,
            priority_class=priority_class,
            metadata=metadata
        )
        if system_prompt:
            # Tokenize system prompt (simulated deterministically via simple unicode ord list if no tokenizer)
            sys_tokens = self._tokenize(system_prompt)
            session.append_message(role="system", content=system_prompt, tokens=sys_tokens)

        self.sessions[session.session_id] = session
        logger.info(f"Created AgentSession '{session.session_id}' with priority={priority_class.value}")
        return session

    def get_session(self, session_id: str) -> AgentSession:
        if session_id not in self.sessions:
            raise KeyError(f"AgentSession '{session_id}' not found.")
        return self.sessions[session_id]

    def _tokenize(self, text: str) -> list[int]:
        """Convert text into pseudo-token ID integers."""
        # Simple fast hash-based pseudo tokenizer mapping words to token integers
        tokens = []
        words = text.split()
        for w in words:
            tok_id = (abs(hash(w)) % 50000) + 1
            tokens.append(tok_id)
        return tokens or [1]

    async def execute_step(
        self,
        session_id: str,
        prompt: str,
        max_tokens: Optional[int] = None,
        policy: Optional[ExecutionPolicy] = None
    ) -> dict[str, Any]:
        """
        Execute a single execution turn for an active agent session.

        1. Tokenizes input prompt and appends to trajectory.
        2. Routes trajectory to optimal worker replica using prefix locality & load balancing.
        3. Invokes backend engine prefill and token generation.
        4. Scans output for tool call interruptions.
        5. If tool call detected: registers tool pause state and triggers KV cache staging/prefetching.
        6. Updates runtime telemetry metrics.
        """
        start_time = time.time()
        session = self.get_session(session_id)
        max_toks = max_tokens or self.config.execution.default_max_tokens

        if prompt:
            prompt_tokens = self._tokenize(prompt)
            session.append_message(role="user", content=prompt, tokens=prompt_tokens)

        # Full context sequence for routing
        full_tokens = session.token_history

        # 1. Select target worker replica via router
        target_replica, route_score = self.router.routing_policy_select(self.router, full_tokens, session_id=session.session_id) \
            if hasattr(self.router, "routing_policy_select") else self.routing_policy.select_replica(self.router, full_tokens, session_id=session.session_id)

        target_replica.active_requests += 1
        session.bound_replica_id = target_replica.replica_id
        self.router.bind_session(session.session_id, target_replica.replica_id)

        # Check prefix match in router Radix Tree
        _, router_hit_ratio = self.router.match_replica_prefix(target_replica.replica_id, full_tokens)

        # 2. Invoke backend engine execution
        backend = self.backends[target_replica.replica_id]
        prompt_text = session.get_formatted_prompt()
        
        try:
            exec_result = await backend.execute_trajectory(
                session_id=session.session_id,
                tokens=full_tokens,
                max_new_tokens=max_toks,
                priority_class=session.priority_class.value,
                prompt_text=prompt_text
            )
        finally:
            target_replica.active_requests = max(0, target_replica.active_requests - 1)
            target_replica.total_processed_requests += 1

        generated_text = exec_result["generated_text"]
        generated_tokens = exec_result["generated_tokens"]
        prefill_hit_ratio = exec_result["prefill_hit_ratio"]
        if prefill_hit_ratio == 0.0 and router_hit_ratio > 0.0:
            prefill_hit_ratio = router_hit_ratio
        ttft_ms = exec_result["ttft_ms"]

        # Register warm prefix back into router replica index
        self.router.register_prefix(target_replica.replica_id, full_tokens + generated_tokens)

        # 3. Check for tool call interruption
        tool_event = self.tool_interrupter.parse_tool_call(generated_text)

        if tool_event:
            # Tool call detected! Pause generation safely
            session.append_message(role="assistant", content=generated_text, tokens=generated_tokens)
            session.set_tool_paused(
                tool_name=tool_event.tool_name,
                tool_args=tool_event.tool_args,
                call_id=tool_event.call_id,
                est_duration_sec=tool_event.est_duration_sec
            )

            # Trigger CPU offload / prefetch registration on backend
            backend.on_tool_pause(session.session_id, tool_event.est_duration_sec)

            self.telemetry.record_tool_interruption(tool_event.tool_name)
            logger.info(
                f"[Engine] Session '{session.session_id}' paused for tool '{tool_event.tool_name}' "
                f"(est. latency {tool_event.est_duration_sec}s)."
            )

            response_data = {
                "session_id": session.session_id,
                "status": SessionStatus.TOOL_PAUSED.value,
                "text": generated_text,
                "tool_call": tool_event.model_dump(),
                "ttft_ms": ttft_ms,
                "prefill_hit_ratio": prefill_hit_ratio,
                "replica_id": target_replica.replica_id,
                "total_latency_ms": (time.time() - start_time) * 1000.0,
            }
        else:
            # Normal completion step
            session.append_message(role="assistant", content=generated_text, tokens=generated_tokens)
            session.status = SessionStatus.ACTIVE

            response_data = {
                "session_id": session.session_id,
                "status": SessionStatus.ACTIVE.value,
                "text": generated_text,
                "tool_call": None,
                "ttft_ms": ttft_ms,
                "prefill_hit_ratio": prefill_hit_ratio,
                "replica_id": target_replica.replica_id,
                "total_latency_ms": (time.time() - start_time) * 1000.0,
            }

        # Update telemetry metrics
        self.telemetry.record_turn(
            ttft_ms=ttft_ms,
            hit_ratio=prefill_hit_ratio,
            output_tokens=len(generated_tokens)
        )

        return response_data

    async def resume_tool(
        self,
        session_id: str,
        tool_result: str,
        max_tokens: Optional[int] = None
    ) -> dict[str, Any]:
        """
        Resume execution of a tool-interrupted agent session after external tool return.
        """
        session = self.get_session(session_id)
        if session.status != SessionStatus.TOOL_PAUSED:
            logger.warning(f"Session '{session_id}' is not in TOOL_PAUSED state (current: {session.status.value}).")

        # 1. Notify backend of tool completion (triggers fast prefetched KV reuse)
        if session.bound_replica_id and session.bound_replica_id in self.backends:
            backend = self.backends[session.bound_replica_id]
            backend.on_tool_resume(session.session_id)

        # 2. Tokenize tool result and append to session trajectory
        result_tokens = self._tokenize(f"Tool Output: {tool_result}")
        session.resume_from_tool(tool_result=tool_result, result_tokens=result_tokens)

        # 3. Continue next turn step execution
        return await self.execute_step(session_id=session_id, prompt="", max_tokens=max_tokens)

    def get_status(self) -> dict[str, Any]:
        """Return diagnostic metrics and cluster status summary."""
        cluster_status = self.router.get_cluster_status()
        backend_stats = {r_id: b.get_stats() for r_id, b in self.backends.items()}
        telemetry_summary = self.telemetry.get_summary()

        return {
            "active_sessions": len(self.sessions),
            "cluster_replicas": len(self.backends),
            "cluster": cluster_status,
            "backends": backend_stats,
            "telemetry": telemetry_summary,
        }
