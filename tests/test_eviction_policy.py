"""
Unit tests for Eviction Policies (AgentSurvivalEvictor vs LRU).
"""

import pytest
from adapt_runtime.cache.radix_tree import RadixNode
from adapt_runtime.cache.eviction_policy import AgentSurvivalEvictor, LRUEvictor


def test_agent_survival_evictor_scores():
    evictor = AgentSurvivalEvictor()

    n_sys = RadixNode(token_ids=[1, 2, 3], node_type="system_prompt")
    n_gen = RadixNode(token_ids=[4, 5, 6], node_type="general")

    score_sys = evictor.calculate_survival_score(n_sys)
    score_gen = evictor.calculate_survival_score(n_gen)

    # System prompt should have significantly higher survival score
    assert score_sys > score_gen

    # Eviction selection should pick lowest survival score (n_gen) first
    selected = evictor.select_nodes_to_evict([n_sys, n_gen], num_tokens_needed=3)
    assert len(selected) == 1
    assert selected[0] is n_gen


def test_lru_evictor():
    evictor = LRUEvictor()

    n_old = RadixNode(token_ids=[1, 2, 3])
    n_old.last_accessed -= 100.0

    n_new = RadixNode(token_ids=[4, 5, 6])

    selected = evictor.select_nodes_to_evict([n_old, n_new], num_tokens_needed=3)
    assert len(selected) == 1
    assert selected[0] is n_old
