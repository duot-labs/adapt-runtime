"""
Console reporter and visual dashboard formatter using Rich.
"""

from typing import Any
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.style import Style

console = Console()


class ConsoleReporter:
    """
    Formats telemetry metrics and benchmark comparison results into clean Rich terminal UI elements.
    """

    @staticmethod
    def print_benchmark_summary(results: dict[str, Any]) -> None:
        """Render side-by-side comparative table for benchmark harness runs."""
        table = Table(
            title="⚡ adapt-runtime Benchmark Performance Comparison ⚡",
            header_style="bold cyan",
            border_style="bright_blue",
            show_header=True
        )

        table.add_column("Metric", style="bold white", justify="left")
        table.add_column("Baseline Serving (LRU)", style="yellow", justify="right")
        table.add_column("adapt-runtime (Prefix-Aware)", style="green", justify="right")
        table.add_column("Improvement / Delta", style="bold green", justify="right")

        base = results["baseline"]
        adapt = results["adapt_runtime"]

        table.add_row(
            "KV-Cache Prefill Hit Rate",
            f"{base['hit_ratio_pct']:.1f}%",
            f"{adapt['hit_ratio_pct']:.1f}%",
            f"+{results['hit_rate_improvement_pct']:.1f}%"
        )
        table.add_row(
            "p50 TTFT Latency",
            f"{base['ttft_p50']:.1f} ms",
            f"{adapt['ttft_p50']:.1f} ms",
            f"{base['ttft_p50'] / max(0.1, adapt['ttft_p50']):.2f}x faster"
        )
        table.add_row(
            "p95 TTFT Latency",
            f"{base['ttft_p95']:.1f} ms",
            f"{adapt['ttft_p95']:.1f} ms",
            f"{results['p95_ttft_speedup']:.2f}x faster"
        )
        table.add_row(
            "p99 TTFT Latency",
            f"{base['ttft_p99']:.1f} ms",
            f"{adapt['ttft_p99']:.1f} ms",
            f"{base['ttft_p99'] / max(0.1, adapt['ttft_p99']):.2f}x faster"
        )
        table.add_row(
            "Total Wall-Clock Time",
            f"{base['wall_clock_sec']:.2f} s",
            f"{adapt['wall_clock_sec']:.2f} s",
            f"{base['wall_clock_sec'] - adapt['wall_clock_sec']:.2f} s saved"
        )
        table.add_row(
            "Workload Throughput (QPS)",
            f"{base['throughput_qps']:.2f} req/s",
            f"{adapt['throughput_qps']:.2f} req/s",
            f"{((adapt['throughput_qps'] - base['throughput_qps']) / max(0.01, base['throughput_qps'])) * 100:.1f}% QPS gain"
        )

        console.print("\n")
        console.print(table)
        console.print(
            Panel(
                f"[bold green]SUMMARY:[/bold green] adapt-runtime achieved a "
                f"[bold yellow]{results['p95_ttft_speedup']}x p95 TTFT latency reduction[/bold yellow] "
                f"and boosted prefill KV-cache hit rate by [bold cyan]+{results['hit_rate_improvement_pct']}%[/bold cyan].",
                title="Result Summary",
                border_style="green"
            )
        )
        console.print("\n")
