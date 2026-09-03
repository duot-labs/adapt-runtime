"""
FastAPI Application factory for adapt-runtime REST server.
"""

from typing import Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from adapt_runtime.config import RuntimeConfig, default_config
from adapt_runtime.execution.engine import AdaptExecutionEngine
from adapt_runtime.server.routes import router


def create_app(
    config: Optional[RuntimeConfig] = None,
    engine: Optional[AdaptExecutionEngine] = None
) -> FastAPI:
    """
    Construct and configure the FastAPI application.
    """
    cfg = config or default_config
    app_engine = engine or AdaptExecutionEngine(config=cfg)

    app = FastAPI(
        title=cfg.server.api_title,
        description="Policy-driven execution runtime and prefix-aware serving layer for multi-round tool-interrupted agentic LLM workloads.",
        version="0.1.0",
    )

    # Attach state
    app.state.config = cfg
    app.state.engine = app_engine

    # Configure CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routes
    app.include_router(router)

    return app
