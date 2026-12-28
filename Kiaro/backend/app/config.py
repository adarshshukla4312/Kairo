"""Typed environment configuration for KAIRO."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.infisical_loader import InfisicalLoadResult, load_infisical_secrets

BACKEND_DIR = Path(__file__).resolve().parent.parent
KIARO_DIR = BACKEND_DIR.parent
ROOT_DIR = KIARO_DIR.parent
_CLOUD_RUN_TMP_DIR = Path("/tmp/kairo")


def _is_cloud_run() -> bool:
    return bool(os.getenv("K_SERVICE", "").strip())


def _default_trace_db_path() -> Path:
    if _is_cloud_run():
        return _CLOUD_RUN_TMP_DIR / "trace_data" / "traces.db"
    return BACKEND_DIR / "trace_data" / "traces.db"


def _default_rag_db_path() -> Path:
    if _is_cloud_run():
        return _CLOUD_RUN_TMP_DIR / "trace_data" / "rag.db"
    return BACKEND_DIR / "trace_data" / "rag.db"


def _default_log_dir() -> Path:
    if _is_cloud_run():
        return _CLOUD_RUN_TMP_DIR / "trace_data" / "logs"
    return BACKEND_DIR / "trace_data" / "logs"


def _default_media_disk_cache_dir() -> Path:
    if _is_cloud_run():
        return _CLOUD_RUN_TMP_DIR / "trace_data" / "media"
    return BACKEND_DIR / "trace_data" / "media"


def _default_model_cache_dir() -> Path:
    local_cache = BACKEND_DIR / "model_cache"
    if _is_cloud_run() and not (local_cache / "kairo-embed-simple-gate" / "model_int8.onnx").is_file():
        return _CLOUD_RUN_TMP_DIR / "model_cache"
    return local_cache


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


INFISICAL_LOAD_RESULT: InfisicalLoadResult = load_infisical_secrets()
_load_env_files()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    groq_api_key: str = Field(default="")
    openrouter_api_key: str = Field(default="")
    cloudflare_account_id: str = Field(default="")
    cloudflare_api_token: str = Field(default="")
    tavily_api_key: str = Field(default="")
    sarvam_api_key: str = Field(default="")
    nace_api_key: str = Field(default="")
    deepgram_api_key: str = Field(default="")
    firecrawl_api_key: str = Field(default="")
    hf_token: str = Field(default="")

    decision_provider: Literal["cf_clef", "drex", "sarvam_clef"] = Field(default="cf_clef")
    llm_primary_provider: Literal["groq", "sarvam"] = Field(default="groq")
    sarvam_base_url: str = Field(default="https://api.sarvam.ai/v2")
    sarvam_fast_model: str = Field(default="sarvam-105b-conversations")
    sarvam_reason_model: str = Field(default="deepseekv4.1-flash-1214")
    sarvam_vision_model: str = Field(default="deepseekv4.1-flash-1214")
    sarvam_vision_fallback_model: str = Field(default="deepseekv4.1-flash-1017")
    nace_base_url: str = Field(default="https://drex.nace.ai")
    drex_model: str = Field(default="drex-max-v2.5")
    deepgram_base_url: str = Field(default="https://api.deepgram.com")
    deepgram_stt_model: str = Field(default="nova-3")
    firecrawl_base_url: str = Field(default="https://api.firecrawl.dev")
    firecrawl_rpm_limit: int = Field(default=18)
    web_search_provider: Literal["auto", "firecrawl", "tavily"] = Field(default="auto")

    verifier_model: str = Field(default="sarvam-105b-conversations")
    large_vision_model: str = Field(default="deepseekv4.1-flash-1214")
    compare_large_model: str = Field(default="deepseek/deepseek-chat-v3-0324")

    sla_ms: float = Field(default=2000.0)
    simple_gate_threshold: float = Field(default=0.65)
    web_gate_threshold: float = Field(default=0.65)
    prompt_guard_block_threshold: float = Field(default=0.85)
    prompt_guard_borderline_threshold: float = Field(default=0.50)

    model_cache_dir: Path = Field(default_factory=_default_model_cache_dir)
    trace_db_path: Path = Field(default_factory=_default_trace_db_path)
    rag_db_path: Path = Field(default_factory=_default_rag_db_path)
    benchmarks_dir: Path = Field(default=BACKEND_DIR / "data" / "benchmarks")
    static_dir: Path | None = Field(default=None)

    kairo_env: str = Field(default="")
    kairo_log_level: str = Field(default="INFO")
    kairo_log_format: str = Field(default="auto")
    kairo_log_to_file: bool | None = Field(default=None)
    kairo_log_dir: Path = Field(default_factory=_default_log_dir)
    kairo_log_redact_content: bool = Field(default=False)
    kairo_log_max_text_chars: int = Field(default=240)
    kairo_run_tag: str = Field(default="")
    kairo_trace_max_rows: int = Field(default=10000)

    kairo_telemetry_backend: str = Field(default="auto")
    cloudflare_d1_database_id: str = Field(default="")
    cloudflare_d1_api_token: str = Field(default="")
    kairo_d1_sync_write: bool = Field(default=False)
    kairo_d1_timeout_s: float = Field(default=8.0)

    kairo_media_backend: str = Field(default="auto")
    cloudflare_r2_bucket: str = Field(default="kairo-media")
    cloudflare_r2_access_key_id: str = Field(default="")
    cloudflare_r2_secret_access_key: str = Field(default="")
    cloudflare_r2_endpoint: str = Field(default="")
    cloudflare_r2_public_url: str = Field(default="")
    cloudflare_r2_region: str = Field(default="auto")
    kairo_r2_prefix: str = Field(default="media")
    kairo_r2_sync_write: bool = Field(default=False)
    kairo_r2_timeout_s: float = Field(default=10.0)
    kairo_r2_defer_live_frames: bool = Field(default=True)
    kairo_media_max_upload_mb: int = Field(default=12)
    kairo_media_archive_max_edge: int = Field(default=1600)
    kairo_media_archive_quality: int = Field(default=82)
    kairo_media_ram_cache_mb: int = Field(default=32)
    kairo_media_disk_cache_dir: Path = Field(default_factory=_default_media_disk_cache_dir)
    kairo_media_disk_cache_mb: int = Field(default=256)

    kairo_save_audio: bool = Field(default=True)
    kairo_r2_audio_prefix: str = Field(default="audio")
    kairo_audio_max_archive_mb: int = Field(default=6)

    kairo_archive_dir: Path = Field(default=ROOT_DIR / "archives")
    kairo_d1_spillover_mb: float = Field(default=400.0)
    kairo_archive_d1_threshold_mb: float = Field(default=325.0)
    kairo_archive_r2_threshold_gb: float = Field(default=6.5)
    kairo_archive_cadence_days: int = Field(default=7)

    langsmith_tracing: bool = Field(default=False)
    langsmith_api_key: str = Field(default="")
    langsmith_agent_id: str = Field(default="")
    langsmith_project: str = Field(default="kairo-orchestrator")
    langsmith_endpoint: str = Field(default="https://api.smith.langchain.com")
    langsmith_workspace_id: str = Field(default="")
    kairo_langsmith_scrub_content: bool = Field(default=False)
    kairo_langsmith_sync_write: bool = Field(default=False)
    kairo_langsmith_timeout_s: float = Field(default=8.0)

    @property
    def resolved_env(self) -> str:
        explicit = self.kairo_env.strip().lower()
        if explicit:
            return explicit
        for marker in ("RENDER", "K_SERVICE", "RAILWAY_ENVIRONMENT", "FLY_APP_NAME"):
            if os.getenv(marker, "").strip().lower() in ("1", "true", "yes") or (
                marker in ("K_SERVICE", "RAILWAY_ENVIRONMENT", "FLY_APP_NAME") and os.getenv(marker, "").strip()
            ):
                return "production"
        return "local"

    @property
    def resolved_log_format(self) -> Literal["json", "pretty"]:
        fmt = self.kairo_log_format.strip().lower()
        if fmt == "json":
            return "json"
        if fmt == "pretty":
            return "pretty"
        return "json" if self.resolved_env == "production" else "pretty"

    @property
    def should_log_to_file(self) -> bool:
        if self.kairo_log_to_file is not None:
            return bool(self.kairo_log_to_file)
        return self.resolved_env == "local"

    @property
    def resolved_d1_api_token(self) -> str:
        dedicated = self.cloudflare_d1_api_token.strip()
        if dedicated and "your_" not in dedicated:
            return dedicated
        shared = self.cloudflare_api_token.strip()
        if shared and "your_" not in shared:
            return shared
        return ""

    @property
    def d1_configured(self) -> bool:
        acct = self.cloudflare_account_id.strip()
        db_id = self.cloudflare_d1_database_id.strip()
        return bool(
            acct
            and "your_" not in acct
            and self.resolved_d1_api_token
            and db_id
            and "your_" not in db_id
        )

    @property
    def resolved_telemetry_backend(self) -> Literal["sqlite", "d1"]:
        mode = self.kairo_telemetry_backend.strip().lower()
        if mode == "sqlite":
            return "sqlite"
        if self.d1_configured:
            return "d1"
        return "sqlite"

    @property
    def resolved_r2_endpoint(self) -> str:
        explicit = self.cloudflare_r2_endpoint.strip().rstrip("/")
        if explicit and "your_" not in explicit:
            return explicit
        acct = self.cloudflare_account_id.strip()
        if acct and "your_" not in acct:
            return f"https://{acct}.r2.cloudflarestorage.com"
        return ""

    @property
    def resolved_r2_public_url(self) -> str:
        url = self.cloudflare_r2_public_url.strip().rstrip("/")
        if url and "your_" not in url:
            return url
        return ""

    @property
    def r2_configured(self) -> bool:
        bucket = self.cloudflare_r2_bucket.strip()
        key_id = self.cloudflare_r2_access_key_id.strip()
        secret = self.cloudflare_r2_secret_access_key.strip()
        endpoint = self.resolved_r2_endpoint
        return bool(
            endpoint
            and "your_" not in endpoint
            and bucket
            and "your_" not in bucket
            and key_id
            and "your_" not in key_id
            and secret
            and "your_" not in secret
        )

    @property
    def resolved_media_backend(self) -> Literal["local", "r2"]:
        mode = self.kairo_media_backend.strip().lower()
        if mode == "local":
            return "local"
        if self.r2_configured:
            return "r2"
        return "local"

    @property
    def should_save_audio(self) -> bool:
        return bool(self.kairo_save_audio and not self.kairo_log_redact_content)

    @property
    def resolved_langsmith_api_key(self) -> str:
        key = self.langsmith_api_key.strip()
        if key and "your_" not in key.lower():
            return key
        return ""

    @property
    def langsmith_enabled(self) -> bool:
        return bool(self.langsmith_tracing and self.resolved_langsmith_api_key)

    @property
    def langsmith_scrub_enabled(self) -> bool:
        return bool(self.kairo_langsmith_scrub_content or self.kairo_log_redact_content)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
