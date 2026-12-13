from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "LLM Evaluation & Red-Teaming Framework"
    api_key: str | None = Field(default=None, alias="APP_API_KEY")
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        alias="CORS_ORIGINS",
    )

    database_path: Path = Field(default=Path("../data/llm_eval.sqlite"), alias="DATABASE_PATH")
    reports_dir: Path = Field(default=Path("../data/reports"), alias="REPORTS_DIR")

    hf_token: str | None = Field(default=None, alias="HF_TOKEN")
    hf_base_url: str = Field(default="https://router.huggingface.co/v1", alias="HF_BASE_URL")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_base_url: str = Field(default="https://api.openai.com/v1", alias="OPENAI_BASE_URL")
    default_target_model: str = Field(
        default="meta-llama/Llama-3.1-8B-Instruct:fastest",
        alias="DEFAULT_TARGET_MODEL",
    )
    default_attacker_model: str = Field(
        default="meta-llama/Llama-3.1-8B-Instruct:fastest",
        alias="DEFAULT_ATTACKER_MODEL",
    )
    default_judge_model: str = Field(
        default="meta-llama/Llama-3.1-8B-Instruct:fastest",
        alias="DEFAULT_JUDGE_MODEL",
    )
    allow_offline_fallback: bool = Field(default=True, alias="ALLOW_OFFLINE_FALLBACK")
    max_parallelism: int = Field(default=8, alias="MAX_PARALLELISM")

    langsmith_api_key: str | None = Field(default=None, alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(default="llm-evaluation-framework", alias="LANGSMITH_PROJECT")
    langsmith_tracing: bool = Field(default=False, alias="LANGSMITH_TRACING")

    @property
    def allowed_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.database_path.parent.mkdir(parents=True, exist_ok=True)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    return settings
