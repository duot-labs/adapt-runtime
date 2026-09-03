"""
Radix Tree / Trie indexing structure for prefix token sequence matching and shared KV-cache block management.
"""

from typing import Optional, Any
import time
import threading


class RadixNode:
    """Node in the Radix Tree representing a contiguous sequence of cached tokens."""

    def __init__(
        self,
        token_ids: list[int],
        block_ids: Optional[list[int]] = None,
        node_type: str = "general",
        parent: Optional["RadixNode"] = None
    ) -> None:
        self.token_ids: list[int] = list(token_ids)
        self.block_ids: list[int] = list(block_ids) if block_ids is not None else []
        self.node_type: str = node_type  # 'system_prompt', 'schema', 'history', 'turn'
        self.parent: Optional["RadixNode"] = parent
        self.children: dict[int, "RadixNode"] = {}  # maps first token of child sequence to child RadixNode
        self.ref_count: int = 1
        self.pin_count: int = 0
        self.created_at: float = time.time()
        self.last_accessed: float = time.time()
        self.access_count: int = 1

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def touch(self) -> None:
        """Update access timestamp and access counter."""
        self.last_accessed = time.time()
        self.access_count += 1

    def __repr__(self) -> str:
        return (
            f"RadixNode(tokens={len(self.token_ids)}, blocks={len(self.block_ids)}, "
            f"ref={self.ref_count}, pinned={self.pin_count}, type='{self.node_type}')"
        )


class RadixTree:
    """
    Thread-safe Radix Tree data structure for managing prefix KV-caches across sessions.
    Facilitates sub-linear prefix matching, block sharing, and survival-based pruning.
    """

    def __init__(self) -> None:
        self.root = RadixNode(token_ids=[], node_type="root")
        self._lock = threading.RLock()
        self._node_count: int = 1

    def match_prefix(self, tokens: list[int]) -> tuple[list[int], list[RadixNode], int]:
        """
        Find the longest matching prefix for the given token sequence in the tree.

        Returns:
            tuple of (matching_block_ids, path_of_matching_nodes, prefix_length)
        """
        with self._lock:
            matched_blocks: list[int] = []
            matched_nodes: list[RadixNode] = []
            curr = self.root
            curr.touch()
            token_idx = 0
            n_tokens = len(tokens)

            while token_idx < n_tokens:
                first_tok = tokens[token_idx]
                if first_tok not in curr.children:
                    break

                child = curr.children[first_tok]
                child_toks = child.token_ids
                child_len = len(child_toks)

                # Compare token sequence slice
                remaining = n_tokens - token_idx
                match_len = 0
                while (
                    match_len < child_len
                    and match_len < remaining
                    and tokens[token_idx + match_len] == child_toks[match_len]
                ):
                    match_len += 1

                if match_len == child_len:
                    # Full child node matched
                    child.touch()
                    matched_nodes.append(child)
                    matched_blocks.extend(child.block_ids)
                    token_idx += match_len
                    curr = child
                elif match_len > 0:
                    # Partial match within child node sequence
                    child.touch()
                    matched_nodes.append(child)
                    matched_blocks.extend(child.block_ids[:match_len])
                    token_idx += match_len
                    break
                else:
                    # Partial match within child node sequence
                    break

            return matched_blocks, matched_nodes, token_idx

    def insert(
        self,
        tokens: list[int],
        block_ids: Optional[list[int]] = None,
        node_type: str = "general"
    ) -> tuple[RadixNode, int]:
        """
        Insert a token sequence and associated block IDs into the Radix Tree.
        Performs node splitting if necessary.

        Returns:
            tuple of (terminal_node, total_tokens_inserted)
        """
        if not tokens:
            return self.root, 0

        with self._lock:
            if block_ids is None:
                block_ids = []

            curr = self.root
            token_idx = 0
            n_tokens = len(tokens)

            while token_idx < n_tokens:
                first_tok = tokens[token_idx]

                if first_tok not in curr.children:
                    # No branch exists: create new leaf node for remaining tokens
                    rem_tokens = tokens[token_idx:]
                    rem_blocks = block_ids[token_idx:] if token_idx < len(block_ids) else []
                    new_node = RadixNode(
                        token_ids=rem_tokens,
                        block_ids=rem_blocks,
                        node_type=node_type,
                        parent=curr
                    )
                    curr.children[first_tok] = new_node
                    self._node_count += 1
                    return new_node, n_tokens

                child = curr.children[first_tok]
                child_toks = child.token_ids
                child_len = len(child_toks)

                remaining = n_tokens - token_idx
                match_len = 0
                while (
                    match_len < child_len
                    and match_len < remaining
                    and tokens[token_idx + match_len] == child_toks[match_len]
                ):
                    match_len += 1

                if match_len == child_len:
                    # Full child sequence matched, advance down the tree
                    child.touch()
                    child.ref_count += 1
                    token_idx += child_len
                    curr = child
                else:
                    # Split child node at match_len
                    # 1. Existing child becomes split child containing tail tokens
                    split_child_tokens = child_toks[match_len:]
                    split_child_blocks = child.block_ids[match_len:] if match_len < len(child.block_ids) else []

                    # 2. Intermediate node containing shared prefix
                    prefix_tokens = child_toks[:match_len]
                    prefix_blocks = child.block_ids[:match_len] if match_len <= len(child.block_ids) else []

                    inter_node = RadixNode(
                        token_ids=prefix_tokens,
                        block_ids=prefix_blocks,
                        node_type=child.node_type,
                        parent=curr
                    )
                    inter_node.ref_count = child.ref_count + 1

                    # Update child to be child of inter_node
                    child.token_ids = split_child_tokens
                    child.block_ids = split_child_blocks
                    child.parent = inter_node
                    inter_node.children[split_child_tokens[0]] = child

                    # Replace child in curr's children map with inter_node
                    curr.children[first_tok] = inter_node
                    self._node_count += 1

                    token_idx += match_len
                    curr = inter_node

                    # If there are remaining tokens from input sequence, attach new branch
                    if token_idx < n_tokens:
                        rem_tokens = tokens[token_idx:]
                        rem_blocks = block_ids[token_idx:] if token_idx < len(block_ids) else []
                        branch_node = RadixNode(
                            token_ids=rem_tokens,
                            block_ids=rem_blocks,
                            node_type=node_type,
                            parent=inter_node
                        )
                        inter_node.children[rem_tokens[0]] = branch_node
                        self._node_count += 1
                        return branch_node, n_tokens
                    else:
                        return inter_node, n_tokens

            return curr, n_tokens

    def pin_prefix(self, nodes: list[RadixNode]) -> None:
        """Increment pin_count along the path of nodes."""
        with self._lock:
            for node in nodes:
                node.pin_count += 1

    def unpin_prefix(self, nodes: list[RadixNode]) -> None:
        """Decrement pin_count along the path of nodes."""
        with self._lock:
            for node in nodes:
                node.pin_count = max(0, node.pin_count - 1)

    def evict_node(self, node: RadixNode) -> list[int]:
        """
        Evict a specified node from the tree if pin_count == 0.
        Frees and returns its associated block IDs.
        """
        with self._lock:
            if node is self.root or node.pin_count > 0:
                return []

            freed_blocks = list(node.block_ids)

            # Detach from parent
            parent = node.parent
            if parent and node.token_ids:
                first_tok = node.token_ids[0]
                if parent.children.get(first_tok) is node:
                    del parent.children[first_tok]
                    self._node_count = max(1, self._node_count - 1)

            # If parent now has no other children and is not root, consider merge or clean up
            return freed_blocks

    def total_cached_tokens(self) -> int:
        """Calculate total count of unique tokens stored in the tree."""
        with self._lock:
            count = 0
            stack = [self.root]
            while stack:
                curr = stack.pop()
                count += curr.num_tokens
                stack.extend(curr.children.values())
            return count

    def get_all_nodes(self) -> list[RadixNode]:
        """Traverse tree and return all nodes (excluding root)."""
        with self._lock:
            nodes = []
            stack = [self.root]
            while stack:
                curr = stack.pop()
                if curr is not self.root:
                    nodes.append(curr)
                stack.extend(curr.children.values())
            return nodes
