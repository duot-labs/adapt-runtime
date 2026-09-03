"""
Telemetry and metrics collector for adapt-runtime.
"""

import time
import numpy as np
from typing import Any
import threading


class RuntimeTelemetry:
    """
    Thread-safe real-time telemetry metrics tracker for serving engine performance.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        
        self.start_time: float = time.time()
        self.total_turns: int = 0
        self.total_output_tokens: int = 0
        
        self.ttft_history_ms: list[float] = []
        self.hit_ratio_history: list[float] = []
        self.tool_interruptions: dict[str, int] = {}

    def record_turn(self, ttft_ms: float, hit_ratio: float, output_tokens: int) -> None:
        with self._lock:
            self.total_turns += 1
            self.total_output_tokens += output_tokens
            self.ttft_history_ms.append(ttft_ms)
            self.hit_ratio_history.append(hit_ratio)

    def record_tool_interruption(self, tool_name: str) -> None:
        with self._lock:
            self.tool_interruptions[tool_name] = self.tool_interruptions.get(tool_name, 0) + 1

    def get_summary(self) -> dict[str, Any]:
        with self._lock:
            elapsed_sec = max(0.001, time.time() - self.start_time)
            
            ttfts = self.ttft_history_ms
            hit_ratios = self.hit_ratio_history

            avg_ttft = float(np.mean(ttfts)) if ttfts else 0.0
            p50_ttft = float(np.percentile(ttfts, 50)) if ttfts else 0.0
            p95_ttft = float(np.percentile(ttfts, 95)) if ttfts else 0.0
            p99_ttft = float(np.percentile(ttfts, 99)) if ttfts else 0.0

            avg_hit_ratio = float(np.mean(hit_ratios)) * 100.0 if hit_ratios else 0.0

            return {
                "uptime_sec": round(elapsed_sec, 2),
                "total_turns": self.total_turns,
                "total_output_tokens": self.total_output_tokens,
                "throughput_qps": round(self.total_turns / elapsed_sec, 2),
                "tokens_per_sec": round(self.total_output_tokens / elapsed_sec, 2),
                "ttft_ms": {
                    "mean": round(avg_ttft, 2),
                    "p50": round(p50_ttft, 2),
                    "p95": round(p95_ttft, 2),
                    "p99": round(p99_ttft, 2),
                },
                "kv_prefill_hit_ratio_pct": round(avg_hit_ratio, 2),
                "tool_interruptions": dict(self.tool_interruptions),
            }
