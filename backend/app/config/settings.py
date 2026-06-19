"""Pydantic-based application settings with environment variable support."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, RedisDsn
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the ClaimAware platform."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "ClaimAware API"
    app_version: str = "0.1.0"
    environment: str = Field(default="development", pattern="^(development|staging|production)$")
    debug: bool = False
    api_v1_prefix: str = "/api/v1"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    # CORS
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])

    # Redis
    redis_url: RedisDsn = Field(default="redis://localhost:6379/0")
    redis_ttl_seconds: int = 3600

    # Logging
    log_level: str = "INFO"
    log_format: str = "json"

    # Pipeline orchestrator
    pipeline_max_retries: int = Field(default=3, ge=1)
    pipeline_retry_delay_seconds: float = Field(default=0.1, ge=0.0)
    pipeline_cache_ttl_seconds: int = Field(default=3600, ge=1)

    # AI / Processing (placeholders)
    max_upload_size_mb: int = 25
    claim_processing_timeout_seconds: int = 300

    # LLM provider configuration
    llm_provider: str = "gemini"
    llm_model: str = "gemini-2.0-flash-001"
    llm_api_key: str = ""
    gemini_api_key: str = ""
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=1)

    # Dataset loader — all competition files are required
    dataset_dir: Path = Field(default=Path("data"))
    claims_filename: str = "claims.csv"
    sample_claims_filename: str = "sample_claims.csv"
    output_filename: str = "output.csv"
    user_history_filename: str = "user_history.csv"
    evidence_requirements_filename: str = "evidence_requirements.csv"


@lru_cache
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
