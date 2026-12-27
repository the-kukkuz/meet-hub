from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "app.db"
DEFAULT_DB_URL = f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"


def resolve_database_url(
    raw_url: str | None = None,
    project_root: Path = PROJECT_ROOT,
) -> str:
    """Resolve DATABASE_URL deterministically relative to the project root.

    Relative SQLite URLs (e.g. ``sqlite:///app.db`` or ``sqlite:///./app.db``)
    are anchored to ``project_root`` so the application and Alembic always
    target the same database regardless of the terminal's working directory.
    """
    if not raw_url or not str(raw_url).strip():
        return f"sqlite:///{(project_root / 'app.db').resolve().as_posix()}"

    url = str(raw_url).strip()
    if not url.startswith("sqlite:///"):
        return url

    path_part = url[len("sqlite:///"):]
    if not path_part or path_part.startswith(":"):
        return url

    db_part, sep, query = path_part.partition("?")
    is_absolute = (
        Path(db_part).is_absolute()
        or db_part.startswith("/")
        or (len(db_part) >= 2 and db_part[1] == ":")
    )
    if is_absolute:
        return url

    resolved = (project_root / db_part).resolve()
    return f"sqlite:///{resolved.as_posix()}{sep}{query}"


class Settings(BaseSettings):
    """Application settings."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Application settings
    app_name: str = "meet-hub"
    environment: str = "development"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000

    # API settings
    api_prefix: str = "/api"
    api_version: str = "v1"

    # Database settings
    database_url: str = DEFAULT_DB_URL

    @field_validator("database_url", mode="before")
    @classmethod
    def _normalize_database_url(cls, value: str | None) -> str:
        return resolve_database_url(value)

    # Groq settings
    groq_api_key: str =""
    groq_model: str = "openai/gpt-oss-120b"
    groq_base_url: str = "https://api.groq.com"

    # Phase 2A / 3 ablation feature flags
    enable_temporal_kg: bool = True
    enable_provenance_check: bool = True


@lru_cache()
def get_settings() -> Settings:
    return Settings()