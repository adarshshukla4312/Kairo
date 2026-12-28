"""Structured, secret-safe logging with ContextVar correlation for local and production runs."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
from contextvars import ContextVar
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.config import Settings

ctx_request_id: ContextVar[str] = ContextVar("kairo_request_id", default="")
ctx_trace_id: ContextVar[str] = ContextVar("kairo_trace_id", default="")
ctx_session_id: ContextVar[str] = ContextVar("kairo_session_id", default="")
ctx_span_id: ContextVar[str] = ContextVar("kairo_span_id", default="")
ctx_environment: ContextVar[str] = ContextVar("kairo_environment", default="")
ctx_run_tag: ContextVar[str] = ContextVar("kairo_run_tag", default="")

_SENSITIVE_KEY_SUBSTRINGS = (
    "api_key",
    "apikey",
    "access_key",
    "signature",
    "token",
    "secret",
    "password",
    "passwd",
    "authorization",
    "cookie",
    "credential",
    "private_key",
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:Bearer|Token)\s+[A-Za-z0-9._\-]{8,}", re.IGNORECASE),
    re.compile(r"AWS4-HMAC-SHA256\s+Credential=[^\s\"',]+(?:,\s*SignedHeaders=[^\s\"',]+)?(?:,\s*Signature=[0-9a-fA-F]+)?", re.IGNORECASE),
    re.compile(r"X-Amz-Signature=[0-9a-fA-F]+", re.IGNORECASE),
    re.compile(r"X-Amz-Credential=[^&\s\"']+", re.IGNORECASE),
    re.compile(r"\bgsk_[A-Za-z0-9_\-]{10,}"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"\bfc-[A-Za-z0-9]{16,}"),
    re.compile(r"\btvly-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\bhf_[A-Za-z0-9_\-]{10,}"),
    re.compile(r"\blsv2_[A-Za-z0-9_\-]{10,}"),
)

_SAFE_TOKEN_TELEMETRY_RE = re.compile(
    r"(?:^|_)(?:"
    r"tokens_per_sec(?:ond)?|"
    r"token_count|"
    r"tokens_delta|"
    r"tokens_used|"
    r"token_budget|"
    r"avg_tokens|"
    r"(?:prompt|completion|max_completion|max|total|reasoning|input|output|cached)_tokens?|"
    r"(?:input|output|prompt|completion)_token_details"
    r")$"
)

_DATA_URI_RE = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+")

_STATE: dict[str, Any] = {
    "configured": False,
    "redact_content": False,
    "max_text_chars": 240,
    "default_env": "local",
    "default_run_tag": "",
    "log_file": None,
}

_RESERVED_RECORD_ATTRS = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "message",
        "asctime",
        "taskName",
        "kairo_component",
        "kairo_event",
        "kairo_duration_ms",
        "kairo_parent_span_id",
        "kairo_fields",
    }
)


def _scrub_string(value: str) -> str:
    cleaned = _DATA_URI_RE.sub(lambda m: f"[DATA_URI len={len(m.group(0))}]", value)
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub("[REDACTED_SECRET]", cleaned)
    return cleaned


def _is_sensitive_key(key: str) -> bool:
    low = key.lower()
    if any(tok in low for tok in _SENSITIVE_KEY_SUBSTRINGS):
        # Fail closed on credential tokens while keeping explicit numeric token telemetry unredacted.
        if "token" in low and not any(
            bad in low for bad in ("api_key", "apikey", "access_key", "signature", "secret", "password", "passwd", "authorization", "cookie", "credential", "private_key")
        ):
            if _SAFE_TOKEN_TELEMETRY_RE.search(low):
                return False
        return True
    return False


def redact_value(value: Any, *, key: str = "", depth: int = 0) -> Any:
    """Recursively scrub secrets, credentials, and base64 image data URIs from log/span values."""
    if key and _is_sensitive_key(key):
        return "[REDACTED]"
    if depth > 6:
        return str(value)[:200]
    if isinstance(value, str):
        return _scrub_string(value)
    if isinstance(value, bytes):
        return f"[BYTES len={len(value)}]"
    if isinstance(value, dict):
        return {str(k): redact_value(v, key=str(k), depth=depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_value(v, depth=depth + 1) for v in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _scrub_string(str(value))


def redact_dict(data: dict[str, Any] | None) -> dict[str, Any]:
    if not data:
        return {}
    return {str(k): redact_value(v, key=str(k)) for k, v in data.items()}


def preview_text(
    text: str,
    *,
    max_chars: int | None = None,
    redact_content: bool | None = None,
) -> str:
    """Return a safe bounded preview (or SHA-256 digest placeholder when redaction is enabled)."""
    raw = text or ""
    should_redact = bool(_STATE["redact_content"] if redact_content is None else redact_content)
    if should_redact:
        digest = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:8]
        return f"[redacted len={len(raw)} sha256={digest}]"
    limit = int(_STATE["max_text_chars"] if max_chars is None else max_chars)
    clean = _scrub_string(re.sub(r"\s+", " ", raw).strip())
    if limit > 0 and len(clean) > limit:
        return clean[:limit] + "..."
    return clean


def _utc_iso_ms(ts: float) -> str:
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _extract_payload(record: logging.LogRecord) -> dict[str, Any]:
    component = getattr(record, "kairo_component", None)
    if not component:
        name = record.name
        component = name[6:] if name.startswith("kairo.") else name
    event = getattr(record, "kairo_event", None) or record.getMessage()
    duration_ms = getattr(record, "kairo_duration_ms", None)
    parent_span_id = getattr(record, "kairo_parent_span_id", None)
    raw_fields = getattr(record, "kairo_fields", None)
    fields: dict[str, Any] = redact_dict(raw_fields if isinstance(raw_fields, dict) else {})
    for k, v in record.__dict__.items():
        if k not in _RESERVED_RECORD_ATTRS and not k.startswith("_") and k not in fields:
            fields[k] = redact_value(v, key=k)

    env = ctx_environment.get() or str(_STATE["default_env"] or "local")
    run_tag = ctx_run_tag.get() or str(_STATE["default_run_tag"] or "")
    payload: dict[str, Any] = {
        "ts": _utc_iso_ms(record.created),
        "level": record.levelname,
        "severity": record.levelname,
        "service": "kairo",
        "env": env,
    }
    if run_tag:
        payload["run_tag"] = run_tag
    payload["component"] = component
    payload["event"] = _scrub_string(str(event))
    req_id = ctx_request_id.get()
    trace_id = ctx_trace_id.get()
    sess_id = ctx_session_id.get()
    span_id = ctx_span_id.get()
    if req_id:
        payload["request_id"] = req_id
    if trace_id:
        payload["trace_id"] = trace_id
    if sess_id:
        payload["session_id"] = sess_id
    if span_id:
        payload["span_id"] = span_id
    if parent_span_id:
        payload["parent_span_id"] = parent_span_id
    if duration_ms is not None:
        payload["duration_ms"] = round(float(duration_ms), 2)
    if fields:
        payload["fields"] = fields
    return payload


class JsonLogFormatter(logging.Formatter):
    """Single-line NDJSON formatter compatible with GCP Cloud Logging / Render / Docker."""

    def format(self, record: logging.LogRecord) -> str:
        payload = _extract_payload(record)
        if record.exc_info:
            payload["exc"] = _scrub_string(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False, default=str)


class PrettyConsoleFormatter(logging.Formatter):
    """Compact human-readable formatter for local development terminals."""

    def format(self, record: logging.LogRecord) -> str:
        payload = _extract_payload(record)
        ts_short = payload["ts"][11:23]  # HH:MM:SS.mmm
        corr = payload.get("trace_id") or payload.get("request_id") or "-"
        parts = [f"{ts_short} {payload['level']:<7} [{corr} | {payload['component']}] {payload['event']}"]
        if "duration_ms" in payload:
            parts.append(f"duration_ms={payload['duration_ms']}")
        fields = payload.get("fields") or {}
        for k, v in list(fields.items())[:12]:
            if isinstance(v, (dict, list)):
                rendered = json.dumps(v, ensure_ascii=False, default=str)
                if len(rendered) > 80:
                    rendered = rendered[:77] + "..."
            else:
                rendered = str(v)
            parts.append(f"{k}={rendered}")
        line = " ".join(parts)
        if record.exc_info:
            line += "\n" + _scrub_string(self.formatException(record.exc_info))
        return line


def _resolve_level(level_name: str) -> int:
    return int(getattr(logging, (level_name or "INFO").strip().upper(), logging.INFO))


def reset_logging_for_tests() -> None:
    """Close and detach all KAIRO handlers and reset configuration state (for tests)."""
    logger = logging.getLogger("kairo")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass
    _STATE["configured"] = False
    _STATE["redact_content"] = False
    _STATE["max_text_chars"] = 240
    _STATE["default_env"] = "local"
    _STATE["default_run_tag"] = ""
    _STATE["log_file"] = None


def configure_logging(settings: Settings | None = None, *, force: bool = False) -> logging.Logger:
    """Configure the root `kairo` logger idempotently for local or production environments."""
    logger = logging.getLogger("kairo")
    if _STATE["configured"] and not force:
        return logger

    if settings is None:
        from app.config import get_settings

        settings = get_settings()

    # Tear down previous handlers to avoid duplicate emissions.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    level = _resolve_level(settings.kairo_log_level)
    resolved_env = settings.resolved_env
    log_format = settings.resolved_log_format
    log_to_file = settings.should_log_to_file

    _STATE["redact_content"] = bool(settings.kairo_log_redact_content)
    _STATE["max_text_chars"] = int(settings.kairo_log_max_text_chars)
    _STATE["default_env"] = resolved_env
    _STATE["default_run_tag"] = settings.kairo_run_tag.strip()

    logger.setLevel(level)
    # Allow pytest caplog propagation in test environments only.
    logger.propagate = resolved_env == "test" or bool(os.getenv("PYTEST_CURRENT_TEST"))

    console_handler = logging.StreamHandler(stream=sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(JsonLogFormatter() if log_format == "json" else PrettyConsoleFormatter())
    logger.addHandler(console_handler)

    log_file_path: Path | None = None
    if log_to_file:
        try:
            log_dir = Path(settings.kairo_log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file_path = log_dir / "kairo.jsonl"
            file_handler = RotatingFileHandler(
                filename=str(log_file_path),
                maxBytes=10 * 1024 * 1024,
                backupCount=5,
                encoding="utf-8",
            )
            file_handler.setLevel(level)
            file_handler.setFormatter(JsonLogFormatter())
            logger.addHandler(file_handler)
        except Exception as exc:
            logger.warning("Failed to initialize rotating log file handler: %s", exc)

    for noisy in ("urllib3", "httpx", "httpcore", "multipart"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _STATE["configured"] = True
    _STATE["log_file"] = str(log_file_path) if log_file_path else None
    return logger


def get_logger(component: str) -> logging.Logger:
    clean = component.strip().lstrip(".")
    return logging.getLogger(f"kairo.{clean}" if clean else "kairo")


def get_logging_runtime_info() -> dict[str, Any]:
    return {
        "configured": bool(_STATE["configured"]),
        "env": str(_STATE["default_env"]),
        "run_tag": str(_STATE["default_run_tag"]),
        "redact_content": bool(_STATE["redact_content"]),
        "log_file": _STATE["log_file"],
    }


def log_event(
    component_or_logger: str | logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    duration_ms: float | None = None,
    parent_span_id: str | None = None,
    exc_info: Any = None,
    **fields: Any,
) -> None:
    """Emit a structured, secret-redacted log record on the named KAIRO component logger."""
    if isinstance(component_or_logger, logging.Logger):
        logger = component_or_logger
        component = logger.name[6:] if logger.name.startswith("kairo.") else logger.name
    else:
        component = str(component_or_logger)
        logger = get_logger(component)
    if not logger.isEnabledFor(level):
        return
    extra: dict[str, Any] = {
        "kairo_component": component,
        "kairo_event": event,
        "kairo_fields": redact_dict(fields),
    }
    if duration_ms is not None:
        extra["kairo_duration_ms"] = round(float(duration_ms), 2)
    if parent_span_id:
        extra["kairo_parent_span_id"] = parent_span_id
    logger.log(level, event, extra=extra, exc_info=exc_info)
