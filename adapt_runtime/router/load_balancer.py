"""
Load balancing algorithms and routing policies for prefix-aware request placement.
"""

from abc import ABC, abstractmethod
from typing import Optional
import logging

from adapt_runtime.router.prefix_router import PrefixAwareRouter, ReplicaState

logger = logging.getLogger(__name__)


class RoutingPolicy(ABC):
    """Abstract base class for load balancing and routing policies."""

    @abstractmethod
    def select_replica(
        self,
        router: PrefixAwareRouter,
        tokens: list[int],
        session_id: Optional[str] = None
    ) -> tuple[ReplicaState, float]:
        """
        Select target worker replica for request execution.

        Returns:
            tuple of (selected_replica, score)
        """
        pass


class PrefixLocalityPolicy(RoutingPolicy):
    """
    Routes strictly to the worker replica with the longest matching prefix KV-cache.
    Breaks ties by selecting the replica with lowest active queue depth.
    """

    def select_replica(
        self,
        router: PrefixAwareRouter,
        tokens: list[int],
        session_id: Optional[str] = None
    ) -> tuple[ReplicaState, float]:
        healthy_replicas = [r for r in router.replicas.values() if r.healthy]
        if not healthy_replicas:
            raise RuntimeError("No healthy worker replicas available in cluster.")

        best_replica: Optional[ReplicaState] = None
        best_match_len = -1
        lowest_queue = float("inf")

        for replica in healthy_replicas:
            match_len, _ = router.match_replica_prefix(replica.replica_id, tokens)
            if (
                match_len > best_match_len
                or (match_len == best_match_len and replica.queue_depth < lowest_queue)
            ):
                best_replica = replica
                best_match_len = match_len
                lowest_queue = replica.queue_depth

        assert best_replica is not None
        score = best_match_len / float(len(tokens)) if tokens else 0.0
        return best_replica, score


class WeightedLocalityPolicy(RoutingPolicy):
    """
    Combines prefix token hit ratio with replica queue load to balance prefill cache reuse
    with compute latency.
    
    Score = alpha * PrefixHitRatio + beta * (1.0 / (1.0 + QueueDepth))
    """

    def __init__(self, prefix_weight: float = 0.7, queue_weight: float = 0.3) -> None:
        self.prefix_weight: float = prefix_weight
        self.queue_weight: float = queue_weight

    def select_replica(
        self,
        router: PrefixAwareRouter,
        tokens: list[int],
        session_id: Optional[str] = None
    ) -> tuple[ReplicaState, float]:
        healthy_replicas = [r for r in router.replicas.values() if r.healthy]
        if not healthy_replicas:
            raise RuntimeError("No healthy worker replicas available in cluster.")

        best_replica: Optional[ReplicaState] = None
        highest_score = -1.0

        for replica in healthy_replicas:
            _, hit_ratio = router.match_replica_prefix(replica.replica_id, tokens)
            queue_score = 1.0 / (1.0 + replica.queue_depth)

            combined_score = (self.prefix_weight * hit_ratio) + (self.queue_weight * queue_score)

            if combined_score > highest_score:
                highest_score = combined_score
                best_replica = replica

        assert best_replica is not None
        return best_replica, highest_score


class SessionStickyPolicy(RoutingPolicy):
    """
    Maintains sticky affinity to the replica that executed previous turns of the session_id,
    falling back to WeightedLocalityPolicy if session is new or bound replica is unhealthy.
    """

    def __init__(self, fallback_policy: Optional[RoutingPolicy] = None) -> None:
        self.fallback_policy: RoutingPolicy = fallback_policy or WeightedLocalityPolicy()

    def select_replica(
        self,
        router: PrefixAwareRouter,
        tokens: list[int],
        session_id: Optional[str] = None
    ) -> tuple[ReplicaState, float]:
        if session_id:
            bound_id = router.get_bound_replica(session_id)
            if bound_id and bound_id in router.replicas:
                replica = router.replicas[bound_id]
                if replica.healthy:
                    _, hit_ratio = router.match_replica_prefix(bound_id, tokens)
                    return replica, hit_ratio

        return self.fallback_policy.select_replica(router, tokens, session_id)


class AdaptiveLoadBalancedPolicy(RoutingPolicy):
    """
    Prefers prefix locality, but dynamically offloads requests to least-loaded replicas
    if the warm replica's active queue depth exceeds a max queue threshold.
    """

    def __init__(self, max_queue_threshold: int = 5) -> None:
        self.max_queue_threshold: int = max_queue_threshold
        self.locality_policy = PrefixLocalityPolicy()

    def select_replica(
        self,
        router: PrefixAwareRouter,
        tokens: list[int],
        session_id: Optional[str] = None
    ) -> tuple[ReplicaState, float]:
        healthy_replicas = [r for r in router.replicas.values() if r.healthy]
        if not healthy_replicas:
            raise RuntimeError("No healthy worker replicas available in cluster.")

        # Try prefix locality first
        primary_replica, score = self.locality_policy.select_replica(router, tokens, session_id)

        # If primary replica queue depth is within threshold, use it
        if primary_replica.queue_depth <= self.max_queue_threshold:
            return primary_replica, score

        # Otherwise, fall back to replica with lowest queue depth
        least_loaded = min(healthy_replicas, key=lambda r: r.queue_depth)
        logger.info(
            f"[AdaptiveRouter] Primary replica '{primary_replica.replica_id}' queue depth ({primary_replica.queue_depth}) "
            f"exceeded threshold ({self.max_queue_threshold}). Offloading to '{least_loaded.replica_id}'."
        )
        _, offload_score = router.match_replica_prefix(least_loaded.replica_id, tokens)
        return least_loaded, offload_score
