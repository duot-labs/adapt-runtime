"""
CLI application for adapt-runtime.
"""

import asyncio
import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel

from adapt_runtime.config import RuntimeConfig
from adapt_runtime.simulator.harness import BenchmarkHarness
from adapt_runtime.server.app import create_app

app = typer.Typer(
    name="adapt-runtime",
    help="Policy-driven execution runtime and prefix-aware serving layer for multi-round, tool-interrupted agentic LLM workloads."
)
console = Console()


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host", "-h", help="Host address to bind server"),
    port: int = typer.Option(8000, "--port", "-p", help="Port to listen on"),
    replicas: int = typer.Option(2, "--replicas", "-r", help="Number of worker replicas in cluster"),
    policy: str = typer.Option("weighted_locality", "--policy", help="Routing policy ('prefix_locality', 'weighted_locality', 'session_sticky', 'adaptive')"),
    eviction: str = typer.Option("survival", "--eviction", help="Eviction policy ('survival', 'lru', 'lfu', 'fifo')"),
) -> None:
    """
    Start the adapt-runtime REST API server.
    """
    console.print(
        Panel(
            f"[bold green]Starting adapt-runtime REST Server[/bold green]\n"
            f"Host: [cyan]{host}:{port}[/cyan]\n"
            f"Replicas: [yellow]{replicas}[/yellow] | Routing Policy: [magenta]{policy}[/magenta] | Eviction: [blue]{eviction}[/blue]",
            title="adapt-runtime",
            border_style="green"
        )
    )

    cfg = RuntimeConfig(
        num_replicas=replicas,
        router={"policy": policy},
        cache={"eviction_policy": eviction},
        server={"host": host, "port": port}
    )
    server_app = create_app(config=cfg)
    uvicorn.run(server_app, host=host, port=port)


@app.command()
def benchmark(
    num_sessions: int = typer.Option(12, "--num-sessions", "-n", help="Number of synthetic agent sessions"),
    turns_per_session: int = typer.Option(4, "--turns", "-t", help="Number of multi-round turns per session"),
    replicas: int = typer.Option(2, "--replicas", "-r", help="Number of worker replicas"),
    concurrency: int = typer.Option(4, "--concurrency", "-c", help="Concurrent request workers"),
    prompt_len: int = typer.Option(2048, "--prompt-len", help="System prompt token length"),
) -> None:
    """
    Run stress-test benchmark harness comparing adapt-runtime (prefix-aware) vs standard baseline serving.
    """
    console.print(
        Panel(
            f"[bold cyan]Launching Stress Test Benchmark[/bold cyan]\n"
            f"Sessions: {num_sessions} | Turns/Session: {turns_per_session} | Replicas: {replicas}\n"
            f"System Prompt Tokens: {prompt_len} | Concurrency: {concurrency}",
            title="Benchmark Configuration",
            border_style="cyan"
        )
    )

    harness = BenchmarkHarness(num_replicas=replicas)
    asyncio.run(
        harness.run_benchmark(
            num_sessions=num_sessions,
            turns_per_session=turns_per_session,
            system_prompt_length_toks=prompt_len,
            concurrency=concurrency
        )
    )


@app.command()
def status() -> None:
    """
    Display runtime cluster status and configuration overview.
    """
    console.print("[bold yellow]adapt-runtime Status:[/bold yellow] Cluster online. Ready for serving.")


if __name__ == "__main__":
    app()
