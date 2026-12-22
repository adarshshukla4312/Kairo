"""Typed environment configuration for KAIRO."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
KIARO_DIR = BACKEND_DIR.parent
ROOT_DIR = KIARO_DIR.parent


def _load_env_files() -> None:
    """Load .env from workspace root, Kiaro root, or backend dir without overwriting real env."""
    for candidate in (ROOT_DIR / ".env", KIARO_DIR / ".env", BACKEND_DIR / ".env"):
        if candidate.is_file():
            for raw in candidate.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_env_files()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    groq_api_key: str = Field(default="")
    openrouter_api_key: str = Field(default="")
    cloudflare_account_id: str = Field(default="")
    cloudflare_api_token: str = Field(default="")
    tavily_api_key: str = Field(default="")
    hf_token: str = Field(default="")

    verifier_model: str = Field(default="deepseek/deepseek-v4.1-flash-1017")
    large_vision_model: str = Field(default="deepseek/deepseek-v4-flash-vision-exp")
    compare_large_model: str = Field(default="deepseek/deepseek-chat-v3-0324")

    sla_ms: float = Field(default=2000.0)
    simple_gate_threshold: float = Field(default=0.65)
    web_gate_threshold: float = Field(default=0.65)
    prompt_guard_block_threshold: float = Field(default=0.85)
    prompt_guard_borderline_threshold: float = Field(default=0.50)

    model_cache_dir: Path = Field(default=BACKEND_DIR / "model_cache")
    trace_db_path: Path = Field(default=BACKEND_DIR / "trace_data" / "traces.db")
    rag_db_path: Path = Field(default=BACKEND_DIR / "trace_data" / "rag.db")
    benchmarks_dir: Path = Field(default=BACKEND_DIR / "data" / "benchmarks")
    static_dir: Path | None = Field(default=None)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
