"""Central configuration, read once from environment variables (.env)."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    adzuna_app_id: str = os.getenv("ADZUNA_APP_ID", "")
    adzuna_app_key: str = os.getenv("ADZUNA_APP_KEY", "")
    adzuna_base_url: str = "https://api.adzuna.com/v1/api/jobs"

    llm_provider: str = os.getenv("LLM_PROVIDER", "openai")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_fallback_model: str = os.getenv("LLM_FALLBACK_MODEL", "")

    min_postings: int = _int("MIN_POSTINGS", 30)          # "enough postings" threshold
    max_broaden_retries: int = _int("MAX_BROADEN_RETRIES", 2)  # spec: at most 2
    max_postings: int = _int("MAX_POSTINGS", 400)         # hard cap on fetched postings
    analysis_batch_size: int = _int("ANALYSIS_BATCH_SIZE", 100)

    http_timeout_s: int = 15
    http_max_retries: int = 3


settings = Settings()
