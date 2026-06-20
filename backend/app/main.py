"""FastAPI application entry point."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.v1.router import api_v1_router
from app.config.settings import Settings, get_settings
from app.logging import get_logger, setup_logging
from app.services.dataset_loader_service import DatasetLoaderService

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan: startup and shutdown hooks."""
    settings: Settings = app.state.settings
    setup_logging(settings)

    try:
        import google.genai
        sdk_version = google.genai.__version__
    except (ImportError, AttributeError):
        sdk_version = "unknown"

    logger.info(
        "Starting %s v%s (env=%s)",
        settings.app_name,
        settings.app_version,
        settings.environment,
    )
    logger.info(
        "LLM configuration: provider=%s model=%s sdk=%s",
        settings.llm_provider,
        settings.llm_model,
        sdk_version,
    )
    logger.info(
        "Cache: redis=%s gemini_api_key=%s",
        settings.redis_url,
        "configured" if settings.gemini_api_key else "not configured",
    )

    loader = DatasetLoaderService(settings=settings)
    bundle = loader.load_all()
    logger.info(
        "Competition datasets loaded: claims=%d samples=%d output=%d history=%d evidence=%d",
        bundle.claims.count,
        bundle.sample_claims.count,
        bundle.output.count,
        bundle.user_history.count,
        bundle.evidence_requirements.count,
    )

    yield


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory for testability and dependency injection."""
    resolved_settings = settings or get_settings()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=__version__,
        description="AI Damage Claim Verification Platform API",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    app.state.settings = resolved_settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_v1_router, prefix=resolved_settings.api_v1_prefix)

    return app


app = create_app()
