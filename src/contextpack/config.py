from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    UPSTREAM_BASE_URL: str = "https://api.anthropic.com"
    UPSTREAM_API_KEY: str = ""
    UPSTREAM_PROVIDER: str = "anthropic"  # "anthropic" or "openai"
    DEFAULT_MODEL: str = "gpt-4o"  # default model for evals/proxy when none specified
    PROXY_PORT: int = 8000
    PROXY_HOST: str = "0.0.0.0"
    DB_PATH: str = str(Path.home() / ".contextpack" / "contextpack.db")
    CODEBOOK_MIN_FREQ: int = 3
    CODEBOOK_NEGOTIATE_AFTER: int = 2
    CODEBOOK_MAX_ENTRIES: int = 50
    CODEBOOK_MIN_TOKEN_SAVINGS: int = 10
    ENABLE_CROSS_SESSION: bool = True
    LOG_LEVEL: str = "INFO"
    REF_THRESHOLD_TOKENS: int = 100      # tokens above which content gets ref-ified
    ENABLE_LAZY_REFS: bool = True         # enable lazy reference loading
    ENABLE_SUMMARIZER: bool = False       # off by default (costs money per summarization)
    SUMMARIZE_THRESHOLD: int = 500        # tokens above which auto-summarize kicks in
    TOKEN_BUDGET: int = 8000             # default token budget for optimizer

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
