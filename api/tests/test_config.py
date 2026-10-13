from app.core.config import Settings


def test_cors_origins_accept_comma_separated_values() -> None:
    settings = Settings(cors_origins="https://web.example, https://admin.example")

    assert settings.cors_origins == ["https://web.example", "https://admin.example"]


def test_cors_origins_accept_comma_separated_environment_value(monkeypatch) -> None:
    monkeypatch.setenv("CORS_ORIGINS", "https://web.example, https://admin.example")

    settings = Settings(_env_file=None)

    assert settings.cors_origins == ["https://web.example", "https://admin.example"]
