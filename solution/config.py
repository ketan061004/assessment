"""Configuration loading without API calls or filesystem writes."""

import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    project_root: Path = PROJECT_ROOT
    openai_api_key: SecretStr = Field(default=SecretStr(""), repr=False)
    openai_model: str = ""
    embedding_model: str = ""
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(default=32, ge=1)
    past_tickets_path: Path
    module_notes_path: Path
    evaluation_path: Path
    index_dir: Path
    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    retrieval_min_score: float = Field(default=0.0, ge=0, le=1)
    retrieval_candidate_k: int = Field(default=20, ge=1)
    retrieval_rrf_k: int = Field(default=60, ge=1)
    retrieval_semantic_threshold: float = Field(default=0.35, ge=0, le=1)
    retrieval_lexical_threshold: float = Field(default=0.2, ge=0, le=1)
    retrieval_query_cache_size: int = Field(default=128, ge=0, le=10000)
    llm_timeout_seconds: float = Field(default=12.0, gt=0)
    llm_max_retries: int = Field(default=0, ge=0)
    llm_max_output_tokens: int = Field(default=2000, ge=128, le=8000)
    llm_max_context_chars: int = Field(default=40000, ge=1000, le=200000)
    llm_input_usd_per_million: float | None = Field(default=None, ge=0)
    llm_output_usd_per_million: float | None = Field(default=None, ge=0)
    llm_cached_usd_per_million: float | None = Field(default=None, ge=0)

    @field_validator("openai_model", "embedding_model")
    @classmethod
    def strip_model(cls, value: str) -> str:
        return value.strip()

    def require_llm(self) -> None:
        """Check credentials only when an LLM operation is requested."""
        if not self.openai_api_key.get_secret_value().strip():
            raise ValueError("Set OPENAI_API_KEY in the environment or .env")
        if not self.openai_model:
            raise ValueError("Set OPENAI_MODEL in the environment or .env")


def load_settings(env_file: str | Path | None = None, *, project_root: Path = PROJECT_ROOT) -> Settings:
    """Process environment overrides .env; relative paths use the project root."""
    root = Path(project_root).resolve()
    values = dict(dotenv_values(env_file if env_file is not None else root / ".env"))
    values.update(os.environ)

    def value(name: str, default: str) -> str:
        result = values.get(name)
        return default if result is None else result

    def path(name: str, default: str) -> Path:
        candidate = Path(value(name, default)).expanduser()
        return (candidate if candidate.is_absolute() else root / candidate).resolve()

    return Settings(
        project_root=root,
        openai_api_key=value("OPENAI_API_KEY", ""),
        openai_model=value("OPENAI_MODEL", ""),
        embedding_model=value("OPENAI_EMBEDDING_MODEL", ""),
        local_embedding_model=value("LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        embedding_batch_size=value("EMBEDDING_BATCH_SIZE", "32"),
        past_tickets_path=path("PAST_TICKETS_PATH", "data/tickets/past_tickets.json"),
        module_notes_path=path("MODULE_NOTES_PATH", "data/modules"),
        evaluation_path=path("EVALUATION_PATH", "data/tickets/practice_tickets.json"),
        index_dir=path("INDEX_DIR", "indexes"),
        retrieval_top_k=value("RETRIEVAL_TOP_K", "5"),
        retrieval_min_score=value("RETRIEVAL_MIN_SCORE", "0"),
        retrieval_candidate_k=value("RETRIEVAL_CANDIDATE_K", "20"),
        retrieval_rrf_k=value("RETRIEVAL_RRF_K", "60"),
        retrieval_semantic_threshold=value("RETRIEVAL_SEMANTIC_THRESHOLD", "0.35"),
        retrieval_lexical_threshold=value("RETRIEVAL_LEXICAL_THRESHOLD", "0.2"),
        retrieval_query_cache_size=value("RETRIEVAL_QUERY_CACHE_SIZE", "128"),
        llm_timeout_seconds=value("LLM_TIMEOUT_SECONDS", "12"),
        llm_max_retries=value("LLM_MAX_RETRIES", "0"),
        llm_max_output_tokens=value("LLM_MAX_OUTPUT_TOKENS", "2000"),
        llm_max_context_chars=value("LLM_MAX_CONTEXT_CHARS", "40000"),
        llm_input_usd_per_million=values.get("LLM_INPUT_USD_PER_MILLION") or None,
        llm_output_usd_per_million=values.get("LLM_OUTPUT_USD_PER_MILLION") or None,
        llm_cached_usd_per_million=values.get("LLM_CACHED_USD_PER_MILLION") or None,
    )
