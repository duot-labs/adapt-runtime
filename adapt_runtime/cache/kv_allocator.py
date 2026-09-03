"""
Paged KV Cache Allocator simulating GPU VRAM physical page blocks and CPU host RAM swap space.
"""

from enum import Enum
from typing import Optional
import time
import threading


class BlockState(str, Enum):
    FREE = "FREE"
    ALLOCATED = "ALLOCATED"
    PINNED = "PINNED"
    SWAPPED = "SWAPPED"


class KVBlock:
    """Represents a single physical KV-cache page block."""

    def __init__(self, block_id: int, device: str = "gpu") -> None:
        self.block_id: int = block_id
        self.device: str = device  # 'gpu' or 'cpu'
        self.state: BlockState = BlockState.FREE
        self.ref_count: int = 0
        self.pin_count: int = 0
        self.tokens: list[int] = []
        self.session_ids: set[str] = set()
        self.last_accessed: float = time.time()
        self.access_count: int = 0

    def touch(self) -> None:
        self.last_accessed = time.time()
        self.access_count += 1

    def __repr__(self) -> str:
        return (
            f"KVBlock(id={self.block_id}, dev={self.device}, state={self.state.value}, "
            f"ref={self.ref_count}, pin={self.pin_count})"
        )


class PagedKVAllocator:
    """
    Manages physical KV-cache blocks across GPU VRAM and CPU Host RAM memory tiers.
    Tracks memory fragmentation, swapping overheads, and block pin status.
    """

    def __init__(self, block_size: int = 16, total_gpu_blocks: int = 1024, total_cpu_blocks: int = 2048) -> None:
        self.block_size: int = block_size
        self.total_gpu_blocks: int = total_gpu_blocks
        self.total_cpu_blocks: int = total_cpu_blocks
        self._lock = threading.RLock()

        # Initialize physical blocks
        self.gpu_blocks: list[KVBlock] = [KVBlock(i, device="gpu") for i in range(total_gpu_blocks)]
        self.cpu_blocks: list[KVBlock] = [KVBlock(i + total_gpu_blocks, device="cpu") for i in range(total_cpu_blocks)]

        self.free_gpu_ids: set[int] = set(range(total_gpu_blocks))
        self.free_cpu_ids: set[int] = set(range(total_gpu_blocks, total_gpu_blocks + total_cpu_blocks))

        # Metrics
        self.swap_out_count: int = 0
        self.swap_in_count: int = 0

    @property
    def free_gpu_block_count(self) -> int:
        with self._lock:
            return len(self.free_gpu_ids)

    @property
    def free_cpu_block_count(self) -> int:
        with self._lock:
            return len(self.free_cpu_ids)

    def allocate_gpu_blocks(self, count: int, session_id: Optional[str] = None) -> list[KVBlock]:
        """Allocate physical GPU VRAM blocks."""
        with self._lock:
            if len(self.free_gpu_ids) < count:
                raise MemoryError(
                    f"Out of GPU KV-cache blocks: requested {count}, but only {len(self.free_gpu_ids)} available."
                )

            allocated: list[KVBlock] = []
            for _ in range(count):
                b_id = self.free_gpu_ids.pop()
                block = self.gpu_blocks[b_id]
                block.state = BlockState.ALLOCATED
                block.ref_count = 1
                block.touch()
                if session_id:
                    block.session_ids.add(session_id)
                allocated.append(block)

            return allocated

    def free_blocks(self, blocks: list[KVBlock], session_id: Optional[str] = None) -> None:
        """Decrement reference count on blocks and free if ref_count reaches 0."""
        with self._lock:
            for block in blocks:
                if session_id and session_id in block.session_ids:
                    block.session_ids.remove(session_id)

                block.ref_count = max(0, block.ref_count - 1)
                if block.ref_count == 0 and block.pin_count == 0:
                    block.state = BlockState.FREE
                    block.tokens = []
                    block.session_ids.clear()

                    if block.device == "gpu":
                        self.free_gpu_ids.add(block.block_id)
                    else:
                        self.free_cpu_ids.add(block.block_id)

    def swap_out_to_cpu(self, blocks: list[KVBlock]) -> list[KVBlock]:
        """Swap GPU VRAM blocks out to CPU host RAM."""
        with self._lock:
            gpu_to_swap = [b for b in blocks if b.device == "gpu" and b.state != BlockState.PINNED]
            if not gpu_to_swap:
                return []

            if len(self.free_cpu_ids) < len(gpu_to_swap):
                raise MemoryError("Out of CPU swap blocks for KV-cache offloading.")

            swapped_blocks: list[KVBlock] = []
            for gpu_block in gpu_to_swap:
                cpu_id = self.free_cpu_ids.pop()
                cpu_block = self.cpu_blocks[cpu_id - self.total_gpu_blocks]

                # Transfer state
                cpu_block.state = BlockState.SWAPPED
                cpu_block.ref_count = gpu_block.ref_count
                cpu_block.tokens = list(gpu_block.tokens)
                cpu_block.session_ids = set(gpu_block.session_ids)
                cpu_block.touch()

                # Free old GPU block
                gpu_block.state = BlockState.FREE
                gpu_block.ref_count = 0
                gpu_block.tokens = []
                gpu_block.session_ids.clear()
                self.free_gpu_ids.add(gpu_block.block_id)

                swapped_blocks.append(cpu_block)
                self.swap_out_count += 1

            return swapped_blocks

    def swap_in_to_gpu(self, cpu_blocks: list[KVBlock]) -> list[KVBlock]:
        """Swap CPU host blocks back into GPU VRAM."""
        with self._lock:
            blocks_to_in = [b for b in cpu_blocks if b.device == "cpu"]
            if not blocks_to_in:
                return []

            if len(self.free_gpu_ids) < len(blocks_to_in):
                raise MemoryError("Insufficient free GPU blocks to swap in KV cache.")

            restored_gpu_blocks: list[KVBlock] = []
            for cpu_block in blocks_to_in:
                gpu_id = self.free_gpu_ids.pop()
                gpu_block = self.gpu_blocks[gpu_id]

                # Transfer state back to GPU
                gpu_block.state = BlockState.ALLOCATED
                gpu_block.ref_count = cpu_block.ref_count
                gpu_block.tokens = list(cpu_block.tokens)
                gpu_block.session_ids = set(cpu_block.session_ids)
                gpu_block.touch()

                # Free CPU swap block
                cpu_block.state = BlockState.FREE
                cpu_block.ref_count = 0
                cpu_block.tokens = []
                cpu_block.session_ids.clear()
                self.free_cpu_ids.add(cpu_block.block_id)

                restored_gpu_blocks.append(gpu_block)
                self.swap_in_count += 1

            return restored_gpu_blocks

    def get_gpu_utilization(self) -> float:
        """Returns VRAM block utilization ratio [0.0, 1.0]."""
        with self._lock:
            used = self.total_gpu_blocks - len(self.free_gpu_ids)
            return used / float(self.total_gpu_blocks)

    def get_stats(self) -> dict:
        """Return memory allocator diagnostic statistics."""
        with self._lock:
            gpu_used = self.total_gpu_blocks - len(self.free_gpu_ids)
            cpu_used = self.total_cpu_blocks - len(self.free_cpu_ids)
            return {
                "total_gpu_blocks": self.total_gpu_blocks,
                "used_gpu_blocks": gpu_used,
                "free_gpu_blocks": len(self.free_gpu_ids),
                "gpu_utilization_pct": round(self.get_gpu_utilization() * 100.0, 2),
                "total_cpu_blocks": self.total_cpu_blocks,
                "used_cpu_blocks": cpu_used,
                "free_cpu_blocks": len(self.free_cpu_ids),
                "swap_out_count": self.swap_out_count,
                "swap_in_count": self.swap_in_count,
            }
