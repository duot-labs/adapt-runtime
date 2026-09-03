"""
Unit tests for Radix Tree data structure.
"""

import pytest
from adapt_runtime.cache.radix_tree import RadixTree, RadixNode


def test_radix_tree_insert_and_match():
    tree = RadixTree()
    tokens1 = [101, 102, 103, 104, 105]
    blocks1 = [1, 2, 3, 4, 5]

    node, inserted = tree.insert(tokens1, blocks1, node_type="system_prompt")
    assert inserted == 5
    assert tree.total_cached_tokens() == 5

    # Match prefix
    matched_blocks, matched_nodes, match_len = tree.match_prefix([101, 102, 103])
    assert match_len == 3
    assert matched_blocks == [1, 2, 3]


def test_radix_tree_node_splitting():
    tree = RadixTree()
    # Shared prefix: [101, 102, 103]
    tokens1 = [101, 102, 103, 201, 202]
    tokens2 = [101, 102, 103, 301, 302]

    tree.insert(tokens1, [1, 2, 3, 4, 5])
    tree.insert(tokens2, [1, 2, 3, 6, 7])

    # Tree should split into intermediate node [101, 102, 103] with 2 children
    matched_blocks, _, match_len = tree.match_prefix([101, 102, 103, 999])
    assert match_len == 3
    assert matched_blocks == [1, 2, 3]


def test_radix_tree_pinning_and_eviction():
    tree = RadixTree()
    node, _ = tree.insert([10, 20, 30], [1, 2, 3])

    # Pin node
    tree.pin_prefix([node])
    assert node.pin_count == 1

    # Attempt eviction while pinned
    freed = tree.evict_node(node)
    assert freed == []

    # Unpin and evict
    tree.unpin_prefix([node])
    freed = tree.evict_node(node)
    assert freed == [1, 2, 3]
