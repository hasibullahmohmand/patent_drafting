
"""Tests for PostgreSQL connection settings."""

from dataclasses import FrozenInstanceError

import pytest
from patent_api.config import DatabaseSettings, load_database_settings


@pytest.fixture
def valid_settings() -> dict:
    return {
        "host": "127.0.0.1",
        "port": 5432,
        "database": "patent_drafting",
        "user": "patent_app",
        "password": "test-password",
        "connect_timeout": 5,
    }


def test_valid_database_settings(valid_settings):
    settings = DatabaseSettings(**valid_settings)

    assert settings.host == "127.0.0.1"
    assert settings.port == 5432
    assert settings.database == "patent_drafting"
    assert settings.user == "patent_app"


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("host", ""),
        ("host", " "),
        ("port", 0),
        ("port", -1),
        ("port", 65536),
        ("database", ""),
        ("user", ""),
        ("password", ""),
        ("connect_timeout", 0),
        ("connect_timeout", -1),
    ],
)
def test_invalid_database_settings(
    valid_settings,
    field_name,
    invalid_value,
):
    valid_settings[field_name] = invalid_value

    with pytest.raises(ValueError):
        DatabaseSettings(**valid_settings)


def test_password_is_hidden_from_repr(valid_settings):
    settings = DatabaseSettings(**valid_settings)

    assert settings.password not in repr(settings)


def test_settings_are_immutable(valid_settings):
    settings = DatabaseSettings(**valid_settings)

    with pytest.raises(FrozenInstanceError):
        settings.port = 5433


def test_load_settings_from_environment(monkeypatch):
    monkeypatch.setenv("POSTGRES_HOST", "localhost")
    monkeypatch.setenv("POSTGRES_PORT", "5433")
    monkeypatch.setenv("POSTGRES_DB", "test_database")
    monkeypatch.setenv("POSTGRES_USER", "test_user")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test-password")
    monkeypatch.setenv("POSTGRES_CONNECT_TIMEOUT", "10")

    settings = load_database_settings()

    assert settings.host == "localhost"
    assert settings.port == 5433
    assert settings.database == "test_database"
    assert settings.user == "test_user"
    assert settings.password == "test-password"
    assert settings.connect_timeout == 10


def test_missing_password_is_rejected(monkeypatch):
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)

    with pytest.raises(ValueError, match="password"):
        load_database_settings()


def test_invalid_port_is_rejected(monkeypatch):
    monkeypatch.setenv("POSTGRES_PORT", "invalid")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test-password")

    with pytest.raises(ValueError):
        load_database_settings()


def test_load_settings_from_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "POSTGRES_PASSWORD=file-password\n",
        encoding="utf-8",
    )

    settings = load_database_settings(env_file)

    assert settings.password == "file-password"


def test_environment_takes_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("POSTGRES_PASSWORD", "environment-password")

    env_file = tmp_path / ".env"
    env_file.write_text(
        "POSTGRES_PASSWORD=file-password\n",
        encoding="utf-8",
    )

    settings = load_database_settings(env_file)

    assert settings.password == "environment-password"


def test_missing_env_file_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_database_settings(tmp_path / "missing.env")
