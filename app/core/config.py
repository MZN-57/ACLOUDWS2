from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Resume Extraction API"
    env: str = "local"
    debug: bool = False
    log_level: str = "INFO"

    database_url: str = "sqlite:///./resume.db"

    storage_backend: str = "local"  # local | s3
    local_files_dir: Path = Path("files")
    s3_bucket_name: str = ""
    aws_region: str = "us-east-1"

    model_dir: Path = Path("app/model")
    base_model_name: str = "dslim/bert-base-NER"
    model_device: str = "cpu"


@lru_cache
def get_settings() -> Settings:
    return Settings()
