"""Centralized environment-based configuration loader."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


def _load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE pairs from .env if present without overriding existing env vars."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime settings for the Personal Budget Assistant."""

    nlu_mode: str
    llm_backend: str
    model_id: str
    ollama_url: str
    ollama_model: str
    ollama_timeout: float
    device: str
    torch_dtype: str
    load_in_4bit: bool
    llm_max_new_tokens: int
    llm_temperature: float
    session_db_path: Path
    api_host: str
    api_port: int
    taxonomy_path: Path
    rules_path: Path
    profiles_path: Path


def get_config() -> AppConfig:
    """Build runtime configuration from environment variables and optional .env file."""
    _load_dotenv(BASE_DIR / ".env")
    db_rel = os.getenv("SESSION_DB_PATH", "sessions/budget_sessions.db")
    db_path = Path(db_rel)
    if not db_path.is_absolute():
        db_path = BASE_DIR / db_path

    return AppConfig(
        nlu_mode=os.getenv("NLU_MODE", "hybrid").strip().lower(),
        llm_backend=os.getenv("LLM_BACKEND", "auto").strip().lower(),
        model_id=os.getenv("MODEL_ID", "Qwen/Qwen2.5-7B-Instruct").strip(),
        ollama_url=os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").strip().rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip(),
        ollama_timeout=float(os.getenv("OLLAMA_TIMEOUT", "120.0")),
        device=os.getenv("DEVICE", "auto").strip(),
        torch_dtype=os.getenv("TORCH_DTYPE", "bfloat16").strip(),
        load_in_4bit=_as_bool(os.getenv("LOAD_IN_4BIT"), default=False),
        llm_max_new_tokens=int(os.getenv("LLM_MAX_NEW_TOKENS", "256")),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
        session_db_path=db_path,
        api_host=os.getenv("API_HOST", "127.0.0.1").strip(),
        api_port=int(os.getenv("API_PORT", "8000")),
        taxonomy_path=DATA_DIR / "taxonomy.json",
        rules_path=DATA_DIR / "budget_rules.json",
        profiles_path=DATA_DIR / "synthetic_profiles.json",
    )
