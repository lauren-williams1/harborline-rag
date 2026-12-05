"""Central configuration for the Harborline RAG assistant.

Two sources, merged into one validated object:
  1. config/settings.yaml  - tunable behaviour (thresholds, top-k, escalation topics).
                             Safe to commit, reviewed like code.
  2. environment / .env    - secrets and per-environment values (API key, model names,
                             fallback switch). Never committed.

The app fails at startup, with a clear error, if either source is invalid. That is
deliberate: a bad threshold should stop a deploy, not silently change answers.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

PIIEntity = Literal[
    "ssn", "itin", "card_number", "bank_account", "email", "phone", "one_time_code"
]


class _Strict(BaseModel):
    """Reject unknown keys so a typo in settings.yaml is an error, not a silent no-op."""
    model_config = ConfigDict(extra="forbid")


class ReleaseConfig(_Strict):
    prompt_version: str = Field(min_length=1)


class IngestConfig(_Strict):
    source_dir: Path
    required_metadata: list[str] = Field(min_length=1)


class ChunkingConfig(_Strict):
    target_tokens: int = Field(gt=0)
    max_tokens: int = Field(gt=0)
    overlap_tokens: int = Field(ge=0)
    keep_tables_intact: bool
    prepend_title_and_heading: bool

    @model_validator(mode="after")
    def _check_sizes(self) -> "ChunkingConfig":
        if self.max_tokens < self.target_tokens:
            raise ValueError("max_tokens must be >= target_tokens")
        if self.overlap_tokens >= self.target_tokens:
            raise ValueError("overlap_tokens must be < target_tokens")
        return self


class RetrievalConfig(_Strict):
    allowed_status: list[str] = Field(min_length=1)
    blocked_audience: list[str]
    vector_top_k: int = Field(gt=0)
    keyword_top_k: int = Field(gt=0)
    rerank_top_n: int = Field(gt=0)
    min_retrieval_score: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_topn(self) -> "RetrievalConfig":
        if self.rerank_top_n > self.vector_top_k:
            raise ValueError("rerank_top_n cannot exceed vector_top_k")
        return self


class GenerationConfig(_Strict):
    temperature: float = Field(ge=0.0, le=1.0)
    max_tokens: int = Field(gt=0)
    require_citations: bool
    min_confidence: float = Field(ge=0.0, le=1.0)
    max_attempts: int = Field(ge=1)


class LatencyBudgetConfig(_Strict):
    time_to_first_token_p99: int = Field(gt=0)
    full_answer_p95: int = Field(gt=0)


class EscalationConfig(_Strict):
    always_escalate_topics: list[str] = Field(min_length=1)
    escalate_on_low_confidence: bool
    escalate_on_validator_failure: bool


class PrivacyConfig(_Strict):
    redact_before_logging: bool
    redact_before_model_call: bool
    entities: list[PIIEntity] = Field(min_length=1)


class LoggingConfig(_Strict):
    format: Literal["jsonl"]
    include_fields: list[str] = Field(min_length=1)


class EnvSettings(BaseSettings):
    """Secrets and per-environment values. Read from real env vars, then .env."""
    model_config = SettingsConfigDict(
        env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    anthropic_api_key: Optional[SecretStr] = None
    generation_model: str = "claude-sonnet-5-5"
    router_model: str = "claude-haiku-5-5"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "BAAI/bge-reranker-base"
    fallback_mode: bool = False
    log_dir: Path = Path("logs")
    index_dir: Path = Path("data/index")
    release_version: str = "0.1.0"


class AppConfig(_Strict):
    env: EnvSettings
    release: ReleaseConfig
    ingest: IngestConfig
    chunking: ChunkingConfig
    retrieval: RetrievalConfig
    generation: GenerationConfig
    latency_budget: LatencyBudgetConfig
    escalation: EscalationConfig
    privacy: PrivacyConfig
    logging: LoggingConfig

    def resolve_path(self, path: Union[str, Path]) -> Path:
        """Make a config path absolute. Relative paths are relative to the project root,
        so the app behaves the same no matter which directory it is launched from."""
        p = Path(path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def require_api_key(self) -> str:
        """Return the API key or fail loudly. Called only where a model call is made,
        so ingest, indexing, and tests work without a key."""
        key = self.env.anthropic_api_key
        if key is None or not key.get_secret_value().strip():
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Add it to .env or the environment."
            )
        return key.get_secret_value()

def load_config(
    settings_path: Union[str, Path, None] = None,
    env_file: Union[str, Path, None] = DEFAULT_ENV_FILE,
) -> AppConfig:
    """Load and validate configuration. Pass env_file=None to ignore any .env file
    (used by tests so results do not depend on a developer's local machine)."""
    path = Path(settings_path) if settings_path else DEFAULT_SETTINGS_PATH
    if not path.exists():
        raise FileNotFoundError(f"Settings file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    return AppConfig(env=EnvSettings(_env_file=env_file), **raw)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Process-wide cached config. Use this in application code."""
    return load_config()