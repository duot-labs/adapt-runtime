"""
Configuration management for adapt-runtime.
"""

from typing import Literal, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class CacheConfig(BaseSettings):
    """Configuration for stateful KV-cache management."""
    block_size: int = Field(default=16, description="Number of tokens per KV cache block")
    total_gpu_blocks: int = Field(default=1024, description="Total physical VRAM blocks allocated per worker replica")
    total_cpu_blocks: int = Field(default=2048, description="Total host RAM blocks available for CPU swapping/offload")
    eviction_policy: Literal["survival", "lru", "lfu", "priority", "fifo"] = Field(
        default="survival",
        description="Eviction policy for cache manager ('survival' uses agent lifetime prediction)"
    )
    enable_prefetching: bool = Field(
        default=True,
        description="Enable predictive KV-cache block staging from CPU to GPU VRAM prior to tool completion"
    )
    prefetch_lead_time_sec: float = Field(
        default=0.300,
        description="Lead time window (in seconds) prior to estimated tool completion to trigger block prefetch"
    )
    system_prompt_pinning: bool = Field(
        default=True,
        description="Pin common system prompt / tool schema blocks to prevent eviction during tool pauses"
    )


class RouterConfig(BaseSettings):
    """Configuration for prefix-aware request routing and load balancing."""
    policy: Literal["prefix_locality", "weighted_locality", "session_sticky", "adaptive"] = Field(
        default="weighted_locality",
        description="Routing algorithm policy for mapping agent trajectories to worker replicas"
    )
    prefix_weight: float = Field(
        default=0.7,
        description="Weight allocated to prefix token hit ratio in weighted locality calculation"
    )
    queue_weight: float = Field(
        default=0.3,
        description="Weight allocated to replica queue depth/load in weighted locality calculation"
    )
    sticky_session_ttl_sec: float = Field(
        default=300.0,
        description="Time-to-live for maintaining replica affinity for an active agent session"
    )


class ExecutionConfig(BaseSettings):
    """Configuration for execution engine and tool pause management."""
    default_max_tokens: int = Field(default=512, description="Default max new generation tokens per turn")
    tool_call_patterns: list[str] = Field(
        default_factory=lambda: [r"<tool_call>.*?</tool_call>", r"\{\s*\"tool\":.*?\}"],
        description="Regex patterns used by ToolInterrupter to parse tool call intentions"
    )
    tool_timeout_sec: float = Field(
        default=60.0,
        description="Default timeout limit for asynchronous tool completion callbacks"
    )
    prefill_chunk_size: int = Field(
        default=512,
        description="Maximum prefill chunk size for chunked prefill execution"
    )


class ServerConfig(BaseSettings):
    """Configuration for REST API server and networking."""
    host: str = Field(default="0.0.0.0", description="Server listening host address")
    port: int = Field(default=8000, description="Server listening port")
    workers: int = Field(default=1, description="Number of server worker processes")
    api_title: str = Field(default="adapt-runtime API", description="FastAPI OpenAPI title")
    cors_origins: list[str] = Field(default_factory=lambda: ["*"], description="Allowed CORS origin origins")


class RuntimeConfig(BaseSettings):
    """Global configuration object aggregating sub-configs for adapt-runtime."""
    model_config = SettingsConfigDict(
        env_prefix="ADAPT_",
        env_nested_delimiter="__",
        case_sensitive=False
    )

    environment: str = Field(default="production", description="Environment mode ('development', 'test', 'production')")
    log_level: str = Field(default="INFO", description="Logging verbosity level")
    num_replicas: int = Field(default=2, description="Number of worker replicas in simulated or cluster deployment")
    
    cache: CacheConfig = Field(default_factory=CacheConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)


# Global default configuration instance
default_config = RuntimeConfig()
