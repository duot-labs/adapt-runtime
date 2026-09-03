"""
Abstract base class for backend LLM serving worker engine adapters.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional


class BaseBackendAdapter(ABC):
    """Abstract interface defining contract for LLM serving engine adapters (vLLM, SGLang, Simulated)."""

    @abstractmethod
    async def execute_trajectory(
        self,
        session_id: str,
        tokens: list[int],
        max_new_tokens: int = 256,
        priority_class: str = "NORMAL"
    ) -> dict[str, Any]:
        """
        Execute trajectory prefill and generation step.

        Returns dict with keys:
            - 'generated_text': str
            - 'generated_tokens': list[int]
            - 'ttft_ms': float
            - 'prefill_hit_ratio': float
        """
        pass

    @abstractmethod
    def on_tool_pause(self, session_id: str, est_duration_sec: float) -> None:
        """Hook called when a session enters tool pause state."""
        pass

    @abstractmethod
    def on_tool_resume(self, session_id: str) -> None:
        """Hook called when a session resumes from tool execution."""
        pass

    @abstractmethod
    def get_stats(self) -> dict[str, Any]:
        """Return diagnostic metrics for backend adapter."""
        pass
