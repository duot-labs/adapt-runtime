"""
Execution policies and SLA specification classes.
"""

from typing import Optional
from pydantic import BaseModel, Field
from adapt_runtime.execution.session import PriorityClass


class ExecutionPolicy(BaseModel):
    """
    Policy specification governing agent execution constraints, SLA budgets,
    and runtime optimization behaviors.
    """

    priority_class: PriorityClass = Field(
        default=PriorityClass.NORMAL,
        description="Priority tier determining eviction survival weight and queue scheduling precedence"
    )
    max_ttft_budget_ms: Optional[float] = Field(
        default=None,
        description="Target Time-To-First-Token SLA budget in milliseconds"
    )
    cache_affinity_weight: float = Field(
        default=0.8,
        description="Weight allocated to KV cache warmness vs worker load balance"
    )
    enable_chunked_prefill: bool = Field(
        default=True,
        description="Enable splitting large system prompts into chunked prefill steps"
    )
    max_prefill_chunk_size: int = Field(
        default=512,
        description="Token chunk size for chunked prefill execution"
    )
    allow_cpu_offload: bool = Field(
        default=True,
        description="Allow swapping inactive KV cache blocks to CPU host memory during tool pauses"
    )
