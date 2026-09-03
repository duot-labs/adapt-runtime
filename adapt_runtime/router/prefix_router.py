"""
Prefix-Aware Request Router tracking cluster topology, replica KV-caches, and token overlap locality.
"""

from typing import Optional
import time
import threading
import logging

from adapt_runtime.cache.radix_tree import RadixTree, RadixNode
from adapt_runtime.cache.kv_allocator import PagedKVAllocator

logger = logging.getLogger(__name__)


class ReplicaState:
    """State representation of a single worker engine replica in the cluster."""

    def __init__(self, replica_id: str, host: str = "127.0.0.1", port: int = 8000, total_gpu_blocks: int = 1024) -> None:
        self.replica_id: str = replica_id
        self.host: str = host
        self.port: int = port
        self.radix_tree: RadixTree = RadixTree()
        self.allocator: PagedKVAllocator = PagedKVAllocator(total_gpu_blocks=total_gpu_blocks)
        
        self.active_requests: int = 0
        self.total_processed_requests: int = 0
        self.avg_ttft_ms: float = 20.0
        self.last_heartbeat: float = time.time()
        self.healthy: bool = True

    @property
    def queue_depth(self) -> int:
        return self.active_requests

    @property
    def gpu_utilization(self) -> float:
        return self.allocator.get_gpu_utilization()

    def update_heartbeat(self) -> None:
        self.last_heartbeat = time.time()

    def __repr__(self) -> str:
        return (
            f"ReplicaState(id='{self.replica_id}', queue={self.active_requests}, "
            f"gpu_util={self.gpu_utilization * 100:.1f}%, cached_toks={self.radix_tree.total_cached_tokens()})"
        )


class PrefixAwareRouter:
    """
    Cluster-wide prefix-aware request router. Evaluates sequence token overlap against
    worker replica warm KV-caches to optimize prefill reuse and balance cluster load.
    """

    def __init__(self) -> None:
        self.replicas: dict[str, ReplicaState] = {}
        self.session_bindings: dict[str, str] = {}  # session_id -> replica_id
        self.session_last_active: dict[str, float] = {}
        self._lock = threading.RLock()

    def add_replica(self, replica_id: str, host: str = "127.0.0.1", port: int = 8000, total_gpu_blocks: int = 1024) -> ReplicaState:
        with self._lock:
            if replica_id in self.replicas:
                logger.info(f"Replica '{replica_id}' already registered. Updating state.")
                return self.replicas[replica_id]

            state = ReplicaState(replica_id=replica_id, host=host, port=port, total_gpu_blocks=total_gpu_blocks)
            self.replicas[replica_id] = state
            logger.info(f"Registered new worker replica: {state}")
            return state

    def remove_replica(self, replica_id: str) -> None:
        with self._lock:
            if replica_id in self.replicas:
                del self.replicas[replica_id]
                # Clean up session bindings associated with this replica
                expired = [s for s, r in self.session_bindings.items() if r == replica_id]
                for s in expired:
                    del self.session_bindings[s]
                logger.info(f"Removed worker replica '{replica_id}'.")

    def register_prefix(self, replica_id: str, tokens: list[int], node_type: str = "general") -> None:
        """Register a new token prefix sequence into a specific worker's Radix tree."""
        with self._lock:
            replica = self.replicas.get(replica_id)
            if replica:
                replica.radix_tree.insert(tokens, node_type=node_type)

    def match_replica_prefix(self, replica_id: str, tokens: list[int]) -> tuple[int, float]:
        """
        Compute matching prefix length and token reuse ratio for a given worker replica.

        Returns:
            tuple of (matched_token_count, hit_ratio [0.0 - 1.0])
        """
        with self._lock:
            replica = self.replicas.get(replica_id)
            if not replica or not tokens:
                return 0, 0.0

            _, _, match_len = replica.radix_tree.match_prefix(tokens)
            hit_ratio = match_len / float(len(tokens)) if tokens else 0.0
            return match_len, hit_ratio

    def bind_session(self, session_id: str, replica_id: str) -> None:
        """Bind session ID to specific replica for sticky session routing."""
        with self._lock:
            self.session_bindings[session_id] = replica_id
            self.session_last_active[session_id] = time.time()

    def get_bound_replica(self, session_id: str, ttl_sec: float = 300.0) -> Optional[str]:
        """Get bound replica if session binding is active and within TTL."""
        with self._lock:
            if session_id not in self.session_bindings:
                return None
            last_active = self.session_last_active.get(session_id, 0.0)
            if (time.time() - last_active) > ttl_sec:
                del self.session_bindings[session_id]
                del self.session_last_active[session_id]
                return None

            replica_id = self.session_bindings[session_id]
            if replica_id in self.replicas and self.replicas[replica_id].healthy:
                return replica_id
            return None

    def get_cluster_status(self) -> list[dict]:
        """Return diagnostic status for all replicas."""
        with self._lock:
            status = []
            for r_id, replica in self.replicas.items():
                status.append({
                    "replica_id": r_id,
                    "host": replica.host,
                    "port": replica.port,
                    "active_requests": replica.queue_depth,
                    "total_processed": replica.total_processed_requests,
                    "gpu_utilization_pct": round(replica.gpu_utilization * 100.0, 2),
                    "cached_tokens": replica.radix_tree.total_cached_tokens(),
                    "healthy": replica.healthy,
                })
            return status
