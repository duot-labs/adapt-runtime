"""
Predictive KV-Cache block prefetcher for proactive staging of offloaded context prior to tool completion.
"""

import asyncio
import time
from typing import Optional, Callable, Awaitable
import logging

from adapt_runtime.cache.kv_allocator import PagedKVAllocator, KVBlock
from adapt_runtime.cache.radix_tree import RadixTree, RadixNode

logger = logging.getLogger(__name__)


class PendingToolPrefetchTask:
    """Tracks state of an active tool invocation awaiting KV-cache prefetching."""

    def __init__(
        self,
        session_id: str,
        tool_name: str,
        est_duration_sec: float,
        swapped_blocks: list[KVBlock],
        token_prefix: list[int]
    ) -> None:
        self.session_id: str = session_id
        self.tool_name: str = tool_name
        self.start_time: float = time.time()
        self.est_duration_sec: float = est_duration_sec
        self.swapped_blocks: list[KVBlock] = swapped_blocks
        self.token_prefix: list[int] = token_prefix
        self.prefetched: bool = False
        self.task_handle: Optional[asyncio.Task] = None

    @property
    def est_completion_time(self) -> float:
        return self.start_time + self.est_duration_sec

    def remaining_time(self) -> float:
        return max(0.0, self.est_completion_time - time.time())


class PredictivePrefetcher:
    """
    Monitors tool executions and schedules asynchronous prefetching of swapped KV-cache blocks
    back into warm VRAM ahead of tool completion.
    """

    def __init__(
        self,
        allocator: PagedKVAllocator,
        radix_tree: RadixTree,
        lead_time_sec: float = 0.300
    ) -> None:
        self.allocator: PagedKVAllocator = allocator
        self.radix_tree: RadixTree = radix_tree
        self.lead_time_sec: float = lead_time_sec
        self.pending_tasks: dict[str, PendingToolPrefetchTask] = {}
        
        # Telemetry counters
        self.prefetch_triggered_count: int = 0
        self.prefetch_success_count: int = 0
        self.prefetch_failed_count: int = 0

    def register_tool_call(
        self,
        session_id: str,
        tool_name: str,
        est_duration_sec: float,
        swapped_blocks: list[KVBlock],
        token_prefix: list[int]
    ) -> None:
        """Register a pending tool invocation and launch prefetch schedule."""
        task = PendingToolPrefetchTask(
            session_id=session_id,
            tool_name=tool_name,
            est_duration_sec=est_duration_sec,
            swapped_blocks=swapped_blocks,
            token_prefix=token_prefix
        )

        # Cancel any previous task for session
        if session_id in self.pending_tasks:
            prev = self.pending_tasks[session_id]
            if prev.task_handle and not prev.task_handle.done():
                prev.task_handle.cancel()

        self.pending_tasks[session_id] = task

        # Schedule background prefetch timer if duration allows
        delay = max(0.0, est_duration_sec - self.lead_time_sec)
        try:
            loop = asyncio.get_running_loop()
            task.task_handle = loop.create_task(self._prefetch_worker(session_id, delay))
        except RuntimeError:
            # If no running event loop, prefetch work will be executed synchronously on demand
            pass

    async def _prefetch_worker(self, session_id: str, delay_sec: float) -> None:
        if delay_sec > 0:
            await asyncio.sleep(delay_sec)

        task = self.pending_tasks.get(session_id)
        if not task or task.prefetched:
            return

        await self.execute_prefetch(session_id)

    async def execute_prefetch(self, session_id: str) -> bool:
        """Execute host-to-device swap-in prefetching for session."""
        task = self.pending_tasks.get(session_id)
        if not task or not task.swapped_blocks or task.prefetched:
            return False

        self.prefetch_triggered_count += 1
        try:
            restored = self.allocator.swap_in_to_gpu(task.swapped_blocks)
            task.prefetched = True
            self.prefetch_success_count += 1
            logger.info(
                f"[Prefetcher] Successfully prefetched {len(restored)} blocks for session '{session_id}' "
                f"prior to tool '{task.tool_name}' return."
            )
            return True
        except MemoryError as e:
            self.prefetch_failed_count += 1
            logger.warning(
                f"[Prefetcher] Failed to prefetch blocks for session '{session_id}': {e}"
            )
            return False

    def complete_tool(self, session_id: str) -> bool:
        """Called when tool completes. Returns True if blocks were prefetched in time."""
        task = self.pending_tasks.pop(session_id, None)
        if not task:
            return False
        if task.task_handle and not task.task_handle.done():
            task.task_handle.cancel()
        return task.prefetched

    def get_stats(self) -> dict:
        return {
            "pending_prefetch_tasks": len(self.pending_tasks),
            "prefetch_triggered_count": self.prefetch_triggered_count,
            "prefetch_success_count": self.prefetch_success_count,
            "prefetch_failed_count": self.prefetch_failed_count,
        }
