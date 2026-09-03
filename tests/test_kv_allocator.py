"""
Unit tests for Paged KV Allocator.
"""

import pytest
from adapt_runtime.cache.kv_allocator import PagedKVAllocator, BlockState


def test_kv_allocator_gpu_allocation():
    allocator = PagedKVAllocator(total_gpu_blocks=10, total_cpu_blocks=20)
    assert allocator.free_gpu_block_count == 10
    assert allocator.get_gpu_utilization() == 0.0

    blocks = allocator.allocate_gpu_blocks(4, session_id="sess_1")
    assert len(blocks) == 4
    assert allocator.free_gpu_block_count == 6
    assert allocator.get_gpu_utilization() == 0.40

    allocator.free_blocks(blocks, session_id="sess_1")
    assert allocator.free_gpu_block_count == 10


def test_kv_allocator_cpu_swapping():
    allocator = PagedKVAllocator(total_gpu_blocks=5, total_cpu_blocks=10)
    gpu_blocks = allocator.allocate_gpu_blocks(3, session_id="sess_swap")
    
    # Swap out to CPU
    swapped_cpu = allocator.swap_out_to_cpu(gpu_blocks)
    assert len(swapped_cpu) == 3
    assert allocator.free_gpu_block_count == 5  # GPU blocks freed!
    assert allocator.free_cpu_block_count == 7

    # Swap back in to GPU
    restored_gpu = allocator.swap_in_to_gpu(swapped_cpu)
    assert len(restored_gpu) == 3
    assert allocator.free_gpu_block_count == 2
    assert allocator.free_cpu_block_count == 10
