from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class GeminiSettings(BaseSettings):
    GOOGLE_API_KEY: str
    GEMINI_ORCHESTRATOR_MODEL: str = "gemini-2.0-flash"
    GEMINI_ANALYST_MODEL: str = "gemini-1.5-flash"
    GEMINI_FACTCHECKER_MODEL: str = "gemini-2.0-flash"
    GEMINI_TEMPERATURE: float = 0.3

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    @model_validator(mode="after")
    def validate_api_key(self) -> "GeminiSettings":
        if not self.GOOGLE_API_KEY:
            raise ValueError(
                "GOOGLE_API_KEY is required. You can get a free key at aistudio.google.com."
            )
        return self


class GroqSettings(BaseSettings):
    GROQ_API_KEY: str
    GROQ_RESEARCHER_MODEL: str = "llama-3.3-70b-versatile"
    GROQ_WRITER_MODEL: str = "mixtral-8x7b-32768"
    GROQ_TEMPERATURE: float = 0.4
    GROQ_MAX_TOKENS: int = 4096

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    @model_validator(mode="after")
    def validate_api_key(self) -> "GroqSettings":
        if not self.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is required. You can get a free key at console.groq.com."
            )
        return self


class SearchSettings(BaseSettings):
    TAVILY_API_KEY: str
    MAX_SEARCH_RESULTS: int = 8

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    @model_validator(mode="after")
    def validate_api_key(self) -> "SearchSettings":
        if not self.TAVILY_API_KEY:
            raise ValueError(
                "TAVILY_API_KEY is required. You can get a free key at app.tavily.com."
            )
        return self


class MemorySettings(BaseSettings):
    PINECONE_API_KEY: str
    PINECONE_INDEX_NAME: str
    PINECONE_ENVIRONMENT: str

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")


class DatabaseSettings(BaseSettings):
    DATABASE_URL: str
    REDIS_URL: str

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")


class ObservabilitySettings(BaseSettings):
    LANGSMITH_API_KEY: Optional[str] = None
    LANGSMITH_PROJECT: Optional[str] = None
    LANGCHAIN_TRACING_V2: bool | str | None = None

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")


class AppSettings(BaseSettings):
    SECRET_KEY: str
    ALLOWED_ORIGINS: str
    RATE_LIMIT_PER_MINUTE: int = 10
    APP_ENV: str = "development"

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")


class Settings(BaseModel):
    gemini: GeminiSettings = Field(default_factory=GeminiSettings)
    groq: GroqSettings = Field(default_factory=GroqSettings)
    search: SearchSettings = Field(default_factory=SearchSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    app: AppSettings = Field(default_factory=AppSettings)


def _validate_startup_required_keys(s: Settings) -> None:
    """
    Validate that critical API keys are present on startup.
    Raises ValueError with guidance on where to obtain keys.
    """
    # These are redundantly validated in the individual settings classes, but
    # this function makes the startup requirement explicit and easy to locate.
    if not s.gemini.GOOGLE_API_KEY:
        raise ValueError(
            "GOOGLE_API_KEY is required. You can get a free key at aistudio.google.com."
        )
    if not s.groq.GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is required. You can get a free key at console.groq.com."
        )
    if not s.search.TAVILY_API_KEY:
        raise ValueError(
            "TAVILY_API_KEY is required. You can get a free key at app.tavily.com."
        )


settings = Settings()
_validate_startup_required_keys(settings)

