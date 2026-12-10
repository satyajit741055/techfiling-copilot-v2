from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[4]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    sec_user_agent: str = Field(min_length=1)
    sec_max_requests_per_second: float = Field(default=5.0, gt=0, le=10)
    data_dir: Path = REPO_ROOT / "data"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "techfiling"


@lru_cache
def get_settings() -> Settings:
    return Settings()
