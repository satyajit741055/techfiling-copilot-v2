import pytest
from pydantic import ValidationError

from techfiling.core.config import Settings

OPTIONAL_VARS = (
    "SEC_MAX_REQUESTS_PER_SECOND",
    "DATA_DIR",
    "QDRANT_URL",
    "QDRANT_COLLECTION",
)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for var in ("SEC_USER_AGENT", *OPTIONAL_VARS):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_missing_sec_user_agent_fails_fast(clean_env: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError, match="sec_user_agent"):
        Settings(_env_file=None)


def test_defaults_apply_when_only_required_field_is_set(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("SEC_USER_AGENT", "Test User test@example.com")

    settings = Settings(_env_file=None)

    assert settings.sec_user_agent == "Test User test@example.com"
    assert settings.sec_max_requests_per_second == 5.0
    assert settings.qdrant_url == "http://localhost:6333"
    assert settings.qdrant_collection == "techfiling"
    assert settings.data_dir.is_absolute()
    assert settings.data_dir.name == "data"
    assert (settings.data_dir.parent / "backend" / "pyproject.toml").is_file()


@pytest.mark.parametrize("rate", ["0", "-1", "11"])
def test_rate_limit_outside_sec_bounds_is_rejected(
    clean_env: pytest.MonkeyPatch, rate: str
) -> None:
    clean_env.setenv("SEC_USER_AGENT", "Test User test@example.com")
    clean_env.setenv("SEC_MAX_REQUESTS_PER_SECOND", rate)

    with pytest.raises(ValidationError, match="sec_max_requests_per_second"):
        Settings(_env_file=None)
