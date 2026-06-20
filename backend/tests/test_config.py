"""Configuration tests."""

from app.config.settings import Settings, get_settings


def test_default_settings():
    settings = Settings()
    assert settings.app_name == "ClaimAware API"
    assert settings.environment == "development"
    assert settings.api_v1_prefix == "/api/v1"


def test_default_llm_model():
    settings = Settings()
    assert settings.llm_model == "gemini-2.5-flash"


def test_settings_singleton():
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2


def test_default_llm_retry_settings():
    settings = Settings()
    assert settings.llm_max_retries == 3
    assert settings.llm_retry_base_delay == 0.5
    assert settings.vlm_max_retries == 2


def test_default_rate_limit_and_concurrency():
    settings = Settings()
    assert settings.rate_limit_burst == 1
    assert settings.rate_limit_sustained_per_second == 0.083
    assert settings.max_concurrent_llm_calls == 1
    assert settings.llm_request_delay_seconds == 12.0
