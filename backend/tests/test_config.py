"""Configuration tests."""

from app.config.settings import Settings, get_settings


def test_default_settings():
    settings = Settings()
    assert settings.app_name == "ClaimAware API"
    assert settings.environment == "development"
    assert settings.api_v1_prefix == "/api/v1"


def test_settings_singleton():
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2
