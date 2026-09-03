"""
Eviction policies for stateful KV-cache management, including AgentSurvivalEvictor
and baseline LRU/LFU/FIFO policies.
"""

from abc import ABC, abstractmethod
from typing import Optional
import time
from adapt_runtime.cache.radix_tree import RadixNode


class CacheEvictionPolicy(ABC):
    """Abstract Base Class for KV-cache eviction policies."""

    @abstractmethod
    def select_nodes_to_evict(
        self,
        nodes: list[RadixNode],
        num_tokens_needed: int,
        session_metadata: Optional[dict] = None
    ) -> list[RadixNode]:
        """
        Select nodes from the candidate list to evict until num_tokens_needed is satisfied.
        """
        pass


class AgentSurvivalEvictor(CacheEvictionPolicy):
    """
    Survival-based eviction policy engineered for multi-round agentic workloads.
    
    Assigns survival score to nodes considering:
    1. Node type (System prompt / Schema are given high survival weight vs conversation tail).
    2. Pin status (Pinned nodes score infinity).
    3. Tool pause lifetime estimation (Nodes belonging to active tool pauses expected to return soon
       are prioritized over idle/abandoned sessions).
    4. Reference counts & Shared prefix depth.
    """

    def __init__(
        self,
        weight_pinned: float = 1e6,
        weight_system_prompt: float = 500.0,
        weight_schema: float = 300.0,
        weight_ref_count: float = 50.0,
        weight_tool_return_proximity: float = 100.0,
        weight_recency: float = 1.0,
    ) -> None:
        self.weight_pinned = weight_pinned
        self.weight_system_prompt = weight_system_prompt
        self.weight_schema = weight_schema
        self.weight_ref_count = weight_ref_count
        self.weight_tool_return_proximity = weight_tool_return_proximity
        self.weight_recency = weight_recency

    def calculate_survival_score(self, node: RadixNode, session_metadata: Optional[dict] = None) -> float:
        if node.pin_count > 0:
            return self.weight_pinned

        score = 0.0

        # Type bonuses
        if node.node_type == "system_prompt":
            score += self.weight_system_prompt
        elif node.node_type == "schema":
            score += self.weight_schema
        elif node.node_type == "history":
            score += 50.0

        # Reference count bonus (shared prefixes are valuable across multiple agents)
        score += (node.ref_count - 1) * self.weight_ref_count

        # Recency score
        age_sec = max(0.0, time.time() - node.last_accessed)
        recency_score = self.weight_recency / (1.0 + (age_sec / 10.0))
        score += recency_score

        # Tool return proximity
        if session_metadata:
            est_return = session_metadata.get("est_tool_return_sec", None)
            if est_return is not None and est_return > 0:
                # Higher score if tool is expected to finish very soon
                score += self.weight_tool_return_proximity / (1.0 + est_return)

        return score

    def select_nodes_to_evict(
        self,
        nodes: list[RadixNode],
        num_tokens_needed: int,
        session_metadata: Optional[dict] = None
    ) -> list[RadixNode]:
        # Filter unpinned nodes
        evictable = [n for n in nodes if n.pin_count == 0]
        if not evictable:
            return []

        # Sort by survival score ascending (lowest survival score evicted first)
        scored_nodes = [(n, self.calculate_survival_score(n, session_metadata)) for n in evictable]
        scored_nodes.sort(key=lambda x: x[1])

        to_evict: list[RadixNode] = []
        tokens_freed = 0

        for node, score in scored_nodes:
            if tokens_freed >= num_tokens_needed:
                break
            to_evict.append(node)
            tokens_freed += node.num_tokens

        return to_evict


class LRUEvictor(CacheEvictionPolicy):
    """Standard Least Recently Used (LRU) eviction policy baseline."""

    def select_nodes_to_evict(
        self,
        nodes: list[RadixNode],
        num_tokens_needed: int,
        session_metadata: Optional[dict] = None
    ) -> list[RadixNode]:
        evictable = [n for n in nodes if n.pin_count == 0]
        evictable.sort(key=lambda n: n.last_accessed)

        to_evict: list[RadixNode] = []
        tokens_freed = 0
        for node in evictable:
            if tokens_freed >= num_tokens_needed:
                break
            to_evict.append(node)
            tokens_freed += node.num_tokens

        return to_evict


class LFUEvictor(CacheEvictionPolicy):
    """Standard Least Frequently Used (LFU) eviction policy baseline."""

    def select_nodes_to_evict(
        self,
        nodes: list[RadixNode],
        num_tokens_needed: int,
        session_metadata: Optional[dict] = None
    ) -> list[RadixNode]:
        evictable = [n for n in nodes if n.pin_count == 0]
        evictable.sort(key=lambda n: n.access_count)

        to_evict: list[RadixNode] = []
        tokens_freed = 0
        for node in evictable:
            if tokens_freed >= num_tokens_needed:
                break
            to_evict.append(node)
            tokens_freed += node.num_tokens

        return to_evict


class FIFOEvictor(CacheEvictionPolicy):
    """First-In, First-Out (FIFO) eviction policy baseline."""

    def select_nodes_to_evict(
        self,
        nodes: list[RadixNode],
        num_tokens_needed: int,
        session_metadata: Optional[dict] = None
    ) -> list[RadixNode]:
        evictable = [n for n in nodes if n.pin_count == 0]
        evictable.sort(key=lambda n: n.created_at)

        to_evict: list[RadixNode] = []
        tokens_freed = 0
        for node in evictable:
            if tokens_freed >= num_tokens_needed:
                break
            to_evict.append(node)
            tokens_freed += node.num_tokens

        return to_evict
