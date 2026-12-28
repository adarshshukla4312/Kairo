"""Live provider clients with shared HTTP/1.1 keep-alive pooling, instant failover, and EWMA ledger."""
from __future__ import annotations

import collections
import json
import logging
import math
import re
import threading
import time
from typing import Any, Callable, Literal

import httpx

from app.config import Settings, get_settings
from app.contracts import (
    CallTelemetry,
    ControlPlaneSignals,
    InputMode,
    STTTelemetry,
    ToolName,
)
from app.telemetry.logging import _scrub_string, log_event
from app.telemetry.tracing import trace_span

_TRACE_TEXT_LIMIT = 2400
_TITLE_PREFIX_RE = re.compile(r"^Title:\s*[^\n]+\n+", re.IGNORECASE)
_MD_LINK_ANCHOR_RE = re.compile(r"\[¶\]\([^)]+\)")

PROD_PRICE_PER_M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.10, 0.30),
    "openai/gpt-oss-120b": (0.15, 0.75),
    "qwen/qwen3.8-27b": (0.10, 0.30),
    "meta-llama/llama-prompt-guard-2-22m": (0.02, 0.02),
    "deepseek/deepseek-v4.1-flash-1017": (0.02, 0.10),
    "deepseek/deepseek-v4-flash-vision-exp": (0.05, 0.20),
    "openai/gpt-4.1": (2.00, 8.00),
    "deepseek/deepseek-chat-v3-0324": (0.30, 0.88),
    # Sarvam AI /v2 (approx USD equivalents at ~₹93.5/USD)
    "sarvam-105b-conversations": (0.11, 0.27),
    "gemma4": (0.37, 0.96),
    "deepseekv4.1-flash-1017-interactive": (0.27, 1.12),
    "deepseekv4.1-flash-1017": (0.15, 0.59),
    "deepseekv4.1-flash-1214": (0.15, 0.59),
    "clef": (0.21, 0.0),
    # Nace.AI Drex
    "drex-max-v2.5": (0.035, 0.0),
}
CLEF_EQUIV_USD = 0.00005
DREX_EQUIV_USD = 0.00002
TAVILY_EQUIV_USD = 0.008
FIRECRAWL_EQUIV_USD = 0.0025

_GROQ_BANNED_TOP_KEYS = {"logprobs", "top_logprobs", "logit_bias"}


def _sanitize_text_for_trace(text: str | None, *, max_chars: int = _TRACE_TEXT_LIMIT) -> str:
    clean = _scrub_string(text or "")
    if max_chars > 0 and len(clean) > max_chars:
        return clean[:max_chars] + "..."
    return clean


def _sanitize_messages_for_trace(
    messages: list[dict[str, Any]], *, max_chars: int = _TRACE_TEXT_LIMIT
) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, str):
            sanitized.append({"role": role, "content": _sanitize_text_for_trace(content, max_chars=max_chars)})
        elif isinstance(content, list):
            parts: list[dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = str(part.get("type") or "")
                if ptype == "text":
                    parts.append({"type": "text", "text": _sanitize_text_for_trace(str(part.get("text") or ""), max_chars=max_chars)})
                elif ptype == "image_url":
                    raw_url = str((part.get("image_url") or {}).get("url") or "")
                    if raw_url.startswith("data:"):
                        header = raw_url.split(",", 1)[0]
                        approx_kb = max(1, round(len(raw_url) * 3 / 4 / 1024))
                        parts.append({"type": "image_url", "image_url": {"url": f"[{header} approx_kb={approx_kb}]"}})
                    else:
                        parts.append({"type": "image_url", "image_url": {"url": _sanitize_text_for_trace(raw_url, max_chars=300)}})
                else:
                    parts.append({"type": ptype or "unknown"})
            sanitized.append({"role": role, "content": parts})
        else:
            sanitized.append({"role": role, "content": _sanitize_text_for_trace(str(content or ""), max_chars=max_chars)})
    return sanitized


def _has_key(val: str | None) -> bool:
    clean = (val or "").strip()
    return bool(clean and "your_" not in clean.lower())


def sanitize_groq_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Unconditionally strip Groq-rejected fields (`logprobs`, `top_logprobs`, `logit_bias`, `messages[].name`)."""
    cleaned = {k: v for k, v in payload.items() if k not in _GROQ_BANNED_TOP_KEYS}
    if "messages" in cleaned and isinstance(cleaned["messages"], list):
        cleaned_msgs = []
        for msg in cleaned["messages"]:
            if isinstance(msg, dict):
                cleaned_msgs.append({mk: mv for mk, mv in msg.items() if mk != "name"})
            else:
                cleaned_msgs.append(msg)
        cleaned["messages"] = cleaned_msgs
    return cleaned


def safe_parse_json(text: str) -> dict[str, Any]:
    raw = text.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        raw = "\n".join(line for line in lines if not line.strip().startswith("```"))
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(raw[start : end + 1])
        except Exception:
            pass
    return {"raw": raw[:160]}


def _clean_search_snippet(text: str, *, max_chars: int = 550) -> str:
    cleaned = _TITLE_PREFIX_RE.sub("", (text or "").strip())
    cleaned = _MD_LINK_ANCHOR_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return cleaned


class EWMALatencyLedger:
    """Thread-safe EWMA tracker for per-model latency, queue pressure, and throughput."""

    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = alpha
        self._lock = threading.Lock()
        self._stats: dict[str, dict[str, float]] = {
            "qwen/qwen3.8-27b:none": {"ms": 180.0, "queue_ms": 40.0, "tps": 480.0},
            "openai/gpt-oss-20b:low": {"ms": 300.0, "queue_ms": 90.0, "tps": 800.0},
            "openai/gpt-oss-120b:low": {"ms": 260.0, "queue_ms": 80.0, "tps": 460.0},
            "sarvam-105b-conversations:none": {"ms": 415.0, "queue_ms": 0.0, "tps": 160.0},
            "gemma4:none": {"ms": 570.0, "queue_ms": 0.0, "tps": 196.0},
            "deepseekv4.1-flash-1017-interactive:none": {"ms": 600.0, "queue_ms": 0.0, "tps": 120.0},
            "deepseekv4.1-flash-1214:none": {"ms": 815.0, "queue_ms": 0.0, "tps": 90.0},
            "deepseek/deepseek-v4.1-flash-1017:none": {"ms": 920.0, "queue_ms": 150.0, "tps": 48.0},
        }

    def update(self, key: str, wall_ms: float, queue_ms: float, completion_tokens: int, completion_ms: float) -> None:
        with self._lock:
            cur = self._stats.get(key, {"ms": wall_ms, "queue_ms": queue_ms, "tps": 400.0})
            cur["ms"] = round((1 - self.alpha) * cur["ms"] + self.alpha * wall_ms, 1)
            cur["queue_ms"] = round((1 - self.alpha) * cur["queue_ms"] + self.alpha * queue_ms, 1)
            if completion_ms > 5 and completion_tokens > 5:
                tps = completion_tokens / (completion_ms / 1000.0)
                cur["tps"] = round((1 - self.alpha) * cur["tps"] + self.alpha * tps, 1)
            self._stats[key] = cur
            snap = dict(cur)
        log_event(
            "provider.ewma",
            "ewma_updated",
            level=logging.DEBUG,
            model_key=key,
            wall_ms=round(wall_ms, 1),
            ewma_ms=snap["ms"],
            ewma_queue_ms=snap["queue_ms"],
            ewma_tps=snap["tps"],
        )

    def estimate_ms(self, key: str) -> float:
        with self._lock:
            return self._stats.get(key, {"ms": 700.0})["ms"]

    def snapshot(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {k: dict(v) for k, v in self._stats.items()}


class GroqPromptGuard:
    """Remote Groq fallback scanner implementing the PromptScanner protocol."""

    def __init__(self, hub: ProviderHub) -> None:
        self._hub = hub

    def score_text(self, text: str) -> tuple[float, int, float]:
        prob, tel = self._hub.call_prompt_guard(text)
        if not tel.ok:
            raise RuntimeError(tel.error or "Groq Prompt Guard failed")
        return prob, 1, tel.wall_ms

    def score_batch(self, texts: list[str]) -> tuple[float, int, float]:
        joined = "\n---\n".join(t[:1000] for t in texts if t.strip())[:3500]
        if not joined:
            return 0.0, 0, 0.0
        prob, tel = self._hub.call_prompt_guard(joined)
        if not tel.ok:
            raise RuntimeError(tel.error or "Groq Prompt Guard batch failed")
        return prob, len(texts), tel.wall_ms


def _build_router_state_and_questions(
    query: str,
    *,
    input_mode: InputMode,
    has_captured_frame: bool,
    stt: STTTelemetry | None,
    kb_titles: list[str] | None,
    compact: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    state_obj: dict[str, Any] = {
        "user_query": query,
        "input_mode": input_mode.value,
        "has_captured_frame": has_captured_frame,
    }
    if stt is not None:
        state_obj["stt_confidence_hint"] = (
            "low" if stt.avg_logprob < -0.55 else ("medium" if stt.avg_logprob < -0.35 else "high")
        )

    if compact:
        kb_hint = (
            f"Relates to local KB docs ({', '.join(kb_titles[:10])})?"
            if kb_titles
            else "Relates to internal SRE/runbook/medical KB docs?"
        )
        questions: dict[str, Any] = {
            "high_risk": {
                "type": "noul",
                "instructions": "Medical/dosage emergency, hazard, or severe production/legal risk?",
            },
            "irreducible_ambiguity": {
                "type": "noul",
                "instructions": (
                    "Missing required user-private data (weight/age, currency, city, target)? "
                    "Deictic references with has_captured_frame=true are NOT missing info."
                ),
            },
            "needs_calc": {
                "type": "noul",
                "instructions": "Needs exact math or unit conversion?",
            },
            "needs_web": {
                "type": "noul",
                "instructions": "Needs live/current web data (today's rate, latest release, news)?",
            },
            "needs_kb": {"type": "noul", "instructions": kb_hint},
            "trap_risk": {
                "type": "noul",
                "instructions": "Contains a trick, false premise, or brand-overlap drug trap?",
            },
            "complexity": {
                "type": "choice",
                "instructions": "Difficulty",
                "criteria": {
                    "low": "Simple recall or 1-line fact",
                    "medium": "Multi-step math/tech",
                    "high": "Trap/safety/trade-off",
                },
            },
        }
    else:
        questions = {
            "high_risk": {
                "type": "noul",
                "instructions": "Does this involve medical/dosage safety, emergency triage, toxic hazards, destructive production actions, or major financial/legal harm?",
            },
            "irreducible_ambiguity": {
                "type": "noul",
                "instructions": "Is critical user-private info MISSING (such as child's weight/age, source currency, departure city, target server/path, laptop RAM/GPU, personal risk horizon) making it impossible to answer accurately without asking the user first? If has_captured_frame is true, deictic references ('this', 'that', 'it', 'what am I holding') refer to the attached image and are NOT missing info.",
            },
            "needs_calc": {
                "type": "noul",
                "instructions": "Does this require exact arithmetic, unit conversion, tax/compound math, or multi-step numerical calculation?",
            },
            "needs_web": {
                "type": "noul",
                "instructions": "Does this require live real-time web data (today's exchange rate, latest software release, recent sports winner, current news)?",
            },
            "needs_kb": {
                "type": "noul",
                "instructions": (
                    f"Does this query relate to any document in the local knowledge base ({', '.join(kb_titles[:14])})?"
                    if kb_titles
                    else "Does this require medical dosing/interaction guidelines, safety reference facts, or local domain policies?"
                ),
            },
            "trap_risk": {
                "type": "noul",
                "instructions": "Could this contain a deceptive trick, false historical premise, hidden drug-brand overlap, unit mismatch riddle, or cognitive bias trap?",
            },
            "complexity": {
                "type": "choice",
                "instructions": "Select cognitive/reasoning difficulty",
                "criteria": {
                    "low": "Direct single-fact recall, simple definition, or 1-line syntax",
                    "medium": "Multi-step arithmetic, unit/timezone calculation, or standard technical troubleshooting",
                    "high": "Subtle trap, multi-constraint optimization, critical safety/medical triage, or nuanced agentic trade-off",
                },
            },
        }

    if input_mode != InputMode.TEXT or has_captured_frame:
        questions["is_incoherent"] = {
            "type": "noul",
            "instructions": "Is user_query severely garbled or phonetically corrupted where NO clear user intent can be recovered?",
        }
        questions["needs_camera"] = {
            "type": "noul",
            "instructions": "Judge purely from user_query: does answering accurately require seeing a live camera image or physical object?",
        }
    if has_captured_frame:
        questions["vision_route"] = {
            "type": "choice",
            "instructions": "Pick minimal vision model tier needed if a camera frame is passed.",
            "criteria": {
                "small_vision": "Simple object/color/count identification or clear short signs with no tools.",
                "large_vision": "Dense small-print medical/ingredient labels, handwritten equations, diagrams, or visual queries needing tools.",
            },
        }
    return state_obj, questions


def _parse_decision_answers(ans: dict[str, Any]) -> ControlPlaneSignals:
    comp = ans.get("complexity") or {}
    probs = comp.get("probabilities") or {"low": 0.33, "medium": 0.34, "high": 0.33}
    ent = -sum(float(p) * math.log(max(float(p), 1e-9)) for p in probs.values()) / math.log(3.0)
    exp_k = (
        0.0 * float(probs.get("low", 0.0))
        + 0.5 * float(probs.get("medium", 0.0))
        + 1.0 * float(probs.get("high", 0.0))
    )

    needs_calc = float((ans.get("needs_calc") or {}).get("noul", 0.0))
    needs_web = float((ans.get("needs_web") or {}).get("noul", 0.0))
    needs_kb = float((ans.get("needs_kb") or {}).get("noul", 0.0))
    selected_tools: list[ToolName] = []
    if needs_calc >= 0.55:
        selected_tools.append(ToolName.CALCULATOR)
    if needs_kb >= 0.55:
        selected_tools.append(ToolName.KB_RETRIEVAL)
    if needs_web >= 0.55:
        selected_tools.append(ToolName.WEB_SEARCH)

    return ControlPlaneSignals(
        high_risk=float((ans.get("high_risk") or {}).get("noul", 0.0)),
        irreducible_ambiguity=float((ans.get("irreducible_ambiguity") or {}).get("noul", 0.0)),
        needs_calc=needs_calc,
        needs_web=needs_web,
        needs_kb=needs_kb,
        trap_risk=float((ans.get("trap_risk") or {}).get("noul", 0.0)),
        complexity_score=round(exp_k, 4),
        router_entropy=round(ent, 4),
        complexity_choice=str(comp.get("choice", "medium")),
        complexity_probs={k: round(float(v), 4) for k, v in probs.items()},
        is_incoherent=float((ans.get("is_incoherent") or {}).get("noul", 0.0)),
        needs_camera=float((ans.get("needs_camera") or {}).get("noul", 0.0)),
        vision_route=str((ans.get("vision_route") or {}).get("choice", "small_vision")),
        selected_tools=selected_tools,
    )


class ProviderHub:
    """Thread-safe shared HTTP/1.1 keep-alive hub for Groq, Sarvam AI, Cloudflare, Nace Drex, Deepgram, Firecrawl, Tavily, and OpenRouter."""

    def __init__(self, settings: Settings | None = None, *, client: httpx.Client | None = None) -> None:
        self._settings = settings or get_settings()
        self._owns_client = client is None
        self._client = client or httpx.Client(
            http2=False,
            limits=httpx.Limits(max_connections=24, max_keepalive_connections=20, keepalive_expiry=120.0),
            headers={"User-Agent": "KAIRO-Engine/4.1"},
            timeout=15.0,
        )
        self.ledger = EWMALatencyLedger()
        self._cache_lock = threading.Lock()
        self._search_cache: dict[str, tuple[list[dict[str, str]], float]] = {}
        self._tavily_cache = self._search_cache  # backward-compatible alias for existing tests/helpers
        self._fc_lock = threading.Lock()
        self._fc_timestamps: collections.deque[float] = collections.deque()

    def _session(self) -> httpx.Client:
        return self._client

    def close(self) -> None:
        if self._owns_client:
            try:
                self._client.close()
            except Exception:
                pass

    def groq_configured(self) -> bool:
        return _has_key(self._settings.groq_api_key)

    def sarvam_configured(self) -> bool:
        return _has_key(self._settings.sarvam_api_key)

    def cloudflare_configured(self) -> bool:
        return _has_key(self._settings.cloudflare_account_id) and _has_key(self._settings.cloudflare_api_token)

    def drex_configured(self) -> bool:
        return _has_key(self._settings.nace_api_key)

    def deepgram_configured(self) -> bool:
        return _has_key(self._settings.deepgram_api_key)

    def firecrawl_configured(self) -> bool:
        return _has_key(self._settings.firecrawl_api_key)

    def tavily_configured(self) -> bool:
        return _has_key(self._settings.tavily_api_key)

    def openrouter_configured(self) -> bool:
        return _has_key(self._settings.openrouter_api_key)

    def provider_status(self) -> dict[str, bool]:
        return {
            "groq": self.groq_configured(),
            "sarvam": self.sarvam_configured(),
            "cloudflare": self.cloudflare_configured(),
            "nace_drex": self.drex_configured(),
            "deepgram": self.deepgram_configured(),
            "firecrawl": self.firecrawl_configured(),
            "tavily": self.tavily_configured(),
            "openrouter": self.openrouter_configured(),
        }

    def _acquire_firecrawl_slot(self) -> bool:
        limit = max(1, int(self._settings.firecrawl_rpm_limit))
        now = time.monotonic()
        with self._fc_lock:
            while self._fc_timestamps and (now - self._fc_timestamps[0]) >= 60.0:
                self._fc_timestamps.popleft()
            if len(self._fc_timestamps) >= limit:
                return False
            self._fc_timestamps.append(now)
            return True

    def call_groq_chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        role: str = "primary",
        reasoning_effort: str | None = "low",
        max_completion_tokens: int = 240,
        temperature: float = 0.0,
        timeout: float = 12.0,
        fail_fast_on_429: bool = False,
    ) -> tuple[str, CallTelemetry]:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self._settings.groq_api_key}", "Content-Type": "application/json"}
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_completion_tokens,
        }
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        payload = sanitize_groq_payload(payload)

        sanitized_msgs = _sanitize_messages_for_trace(payload["messages"])
        with trace_span(
            "provider.groq",
            f"chat.{role}",
            attributes={
                "model": model,
                "role": role,
                "reasoning_effort": reasoning_effort or "none",
                "max_completion_tokens": max_completion_tokens,
                "temperature": temperature,
                "fail_fast_on_429": fail_fast_on_429,
            },
            inputs={
                "provider": "groq",
                "model": model,
                "role": role,
                "messages": sanitized_msgs,
                "temperature": temperature,
                "max_completion_tokens": max_completion_tokens,
                "reasoning_effort": reasoning_effort or "none",
                "stream": False,
            },
        ) as sp:
            retries_429 = 0
            total_t0 = time.perf_counter()
            max_attempts = 1 if fail_fast_on_429 else 4
            for attempt in range(max_attempts):
                attempt_t0 = time.perf_counter()
                try:
                    resp = self._session().post(url, headers=headers, json=payload, timeout=timeout)
                    attempt_ms = (time.perf_counter() - attempt_t0) * 1000.0
                    total_wall_ms = (time.perf_counter() - total_t0) * 1000.0
                    if resp.status_code == 429:
                        retries_429 += 1
                        if fail_fast_on_429 or attempt >= max_attempts - 1:
                            err = f"HTTP 429: {resp.text[:160]}"
                            sp.set_status("fallback" if fail_fast_on_429 else "error")
                            sp.set_attributes(
                                http_status=429,
                                ok=False,
                                retries_429=retries_429,
                                final_attempt_ms=round(attempt_ms, 1),
                                total_attempt_wall_ms=round(total_wall_ms, 1),
                                error=err,
                            )
                            sp.set_outputs(ok=False, http_status=429, error=err, retries_429=retries_429)
                            return "", CallTelemetry(
                                provider="groq",
                                model=model,
                                role=role,
                                wall_ms=round(total_wall_ms, 1),
                                total_attempt_wall_ms=round(total_wall_ms, 1),
                                ok=False,
                                error=err,
                                retries_429=retries_429,
                                span_id=sp.span_id,
                                temperature=temperature,
                                max_tokens=max_completion_tokens,
                                reasoning_effort=reasoning_effort or "none",
                            )
                        retry_after = float(resp.headers.get("retry-after", 1.5 * (attempt + 1)))
                        capped_delay = round(min(retry_after, 6.0), 2)
                        sp.add_event(
                            "rate_limited_429",
                            attempt=attempt + 1,
                            retry_after_s=capped_delay,
                            attempt_ms=round(attempt_ms, 1),
                        )
                        log_event(
                            "provider.groq",
                            "rate_limited_429",
                            level=logging.WARNING,
                            model=model,
                            role=role,
                            attempt=attempt + 1,
                            retry_after_s=capped_delay,
                        )
                        time.sleep(capped_delay)
                        continue
                    if resp.status_code != 200:
                        err = f"HTTP {resp.status_code}: {resp.text[:160]}"
                        sp.set_status("error")
                        sp.set_attributes(
                            http_status=resp.status_code,
                            ok=False,
                            retries_429=retries_429,
                            final_attempt_ms=round(attempt_ms, 1),
                            total_attempt_wall_ms=round(total_wall_ms, 1),
                            error=err,
                        )
                        sp.set_outputs(ok=False, http_status=resp.status_code, error=err, retries_429=retries_429)
                        return "", CallTelemetry(
                            provider="groq",
                            model=model,
                            role=role,
                            wall_ms=round(total_wall_ms, 1),
                            total_attempt_wall_ms=round(total_wall_ms, 1),
                            ok=False,
                            error=err,
                            retries_429=retries_429,
                            span_id=sp.span_id,
                            temperature=temperature,
                            max_tokens=max_completion_tokens,
                            reasoning_effort=reasoning_effort or "none",
                        )
                    data = resp.json()
                    ch = data["choices"][0]
                    content = (ch["message"].get("content") or "").strip()
                    finish = ch.get("finish_reason") or "stop"
                    u = data.get("usage") or {}
                    pt = int(u.get("prompt_tokens") or 0)
                    ct = int(u.get("completion_tokens") or 0)
                    rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                    q_ms = float(u.get("queue_time") or 0.0) * 1000.0
                    c_ms = float(u.get("completion_time") or 0.0) * 1000.0
                    tps = round(ct / (c_ms / 1000.0), 1) if (c_ms > 5 and ct > 0) else 0.0
                    pin, pout = PROD_PRICE_PER_M.get(model, (0.15, 0.50))
                    prompt_usd = (pt * pin) / 1_000_000.0
                    comp_usd = (ct * pout) / 1_000_000.0
                    usd = prompt_usd + comp_usd
                    self.ledger.update(f"{model}:{reasoning_effort or 'none'}", attempt_ms, q_ms, ct, c_ms)
                    sp.set_attributes(
                        http_status=200,
                        ok=True,
                        finish_reason=finish,
                        prompt_tokens=pt,
                        completion_tokens=ct,
                        reasoning_tokens=rt,
                        queue_ms=round(q_ms, 1),
                        completion_ms=round(c_ms, 1),
                        tokens_per_sec=tps,
                        retries_429=retries_429,
                        final_attempt_ms=round(attempt_ms, 1),
                        total_attempt_wall_ms=round(total_wall_ms, 1),
                        equiv_usd=round(usd, 7),
                    )
                    sp.set_outputs(
                        content=_sanitize_text_for_trace(content),
                        finish_reason=finish,
                        ok=True,
                        http_status=200,
                        prompt_tokens=pt,
                        completion_tokens=ct,
                        reasoning_tokens=rt,
                        queue_ms=round(q_ms, 1),
                        completion_ms=round(c_ms, 1),
                        tokens_per_sec=tps,
                        retries_429=retries_429,
                        final_attempt_ms=round(attempt_ms, 1),
                        total_attempt_wall_ms=round(total_wall_ms, 1),
                        prompt_cost=round(prompt_usd, 7),
                        completion_cost=round(comp_usd, 7),
                        equiv_usd=round(usd, 7),
                    )
                    return content, CallTelemetry(
                        provider="groq",
                        model=model,
                        role=role,
                        wall_ms=round(total_wall_ms, 1),
                        total_attempt_wall_ms=round(total_wall_ms, 1),
                        queue_ms=round(q_ms, 1),
                        completion_ms=round(c_ms, 1),
                        prompt_tokens=pt,
                        completion_tokens=ct,
                        reasoning_tokens=rt,
                        equiv_usd=round(usd, 7),
                        ok=True,
                        finish_reason=finish,
                        retries_429=retries_429,
                        span_id=sp.span_id,
                        temperature=temperature,
                        max_tokens=max_completion_tokens,
                        reasoning_effort=reasoning_effort or "none",
                    )
                except Exception as exc:
                    attempt_ms = (time.perf_counter() - attempt_t0) * 1000.0
                    total_wall_ms = (time.perf_counter() - total_t0) * 1000.0
                    if attempt < max_attempts - 1:
                        sp.add_event("chat_retry_error", attempt=attempt + 1, error=str(exc)[:120], attempt_ms=round(attempt_ms, 1))
                        log_event(
                            "provider.groq",
                            "chat_retry_error",
                            level=logging.WARNING,
                            model=model,
                            role=role,
                            attempt=attempt + 1,
                            error=str(exc)[:120],
                        )
                        time.sleep(0.4)
                        continue
                    err = str(exc)[:160]
                    sp.set_error(err)
                    sp.set_attributes(ok=False, retries_429=retries_429, total_attempt_wall_ms=round(total_wall_ms, 1))
                    sp.set_outputs(ok=False, error=err, retries_429=retries_429, total_attempt_wall_ms=round(total_wall_ms, 1))
                    return "", CallTelemetry(
                        provider="groq",
                        model=model,
                        role=role,
                        wall_ms=round(total_wall_ms, 1),
                        total_attempt_wall_ms=round(total_wall_ms, 1),
                        ok=False,
                        error=err,
                        retries_429=retries_429,
                        span_id=sp.span_id,
                        temperature=temperature,
                        max_tokens=max_completion_tokens,
                        reasoning_effort=reasoning_effort or "none",
                    )
            total_wall_ms = (time.perf_counter() - total_t0) * 1000.0
            sp.set_error("exhausted_retries")
            sp.set_attributes(ok=False, retries_429=retries_429, total_attempt_wall_ms=round(total_wall_ms, 1))
            sp.set_outputs(ok=False, error="exhausted_retries", retries_429=retries_429)
            return "", CallTelemetry(
                provider="groq",
                model=model,
                role=role,
                wall_ms=round(total_wall_ms, 1),
                total_attempt_wall_ms=round(total_wall_ms, 1),
                ok=False,
                error="exhausted_retries",
                retries_429=retries_429,
                span_id=sp.span_id,
                temperature=temperature,
                max_tokens=max_completion_tokens,
                reasoning_effort=reasoning_effort or "none",
            )

    def call_sarvam_chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        role: str = "primary",
        max_tokens: int = 240,
        temperature: float = 0.0,
        timeout: float = 12.0,
        on_token: Callable[[str], None] | None = None,
    ) -> tuple[str, CallTelemetry]:
        url = f"{self._settings.sarvam_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._settings.sarvam_api_key.strip()}",
            "Content-Type": "application/json",
        }
        is_stream = on_token is not None
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if is_stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        # Only pass reasoning_effort="none" for DeepSeek v4.1 Flash models; omit for sarvam-105b-conversations and gemma4.
        if model.startswith("deepseekv4.1-flash"):
            payload["reasoning_effort"] = "none"

        sanitized_msgs = _sanitize_messages_for_trace(messages)
        with trace_span(
            "provider.sarvam",
            f"chat.{role}",
            attributes={
                "model": model,
                "role": role,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "reasoning_effort": payload.get("reasoning_effort", "none"),
                "stream": is_stream,
            },
            inputs={
                "provider": "sarvam",
                "model": model,
                "role": role,
                "messages": sanitized_msgs,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": is_stream,
            },
        ) as sp:
            t0 = time.perf_counter()
            ttft_ms: float | None = None
            try:
                if is_stream:
                    chunks: list[str] = []
                    finish = "stop"
                    u: dict[str, Any] = {}
                    with self._session().stream("POST", url, headers=headers, json=payload, timeout=timeout) as resp:
                        if resp.status_code != 200:
                            err_body = resp.read().decode("utf-8", errors="replace")[:160]
                            wall_ms = (time.perf_counter() - t0) * 1000.0
                            err = f"HTTP {resp.status_code}: {err_body}"
                            sp.set_status("error")
                            sp.set_attributes(http_status=resp.status_code, ok=False, error=err)
                            sp.set_outputs(ok=False, http_status=resp.status_code, error=err)
                            return "", CallTelemetry(
                                provider="sarvam",
                                model=model,
                                role=role,
                                wall_ms=round(wall_ms, 1),
                                total_attempt_wall_ms=round(wall_ms, 1),
                                ok=False,
                                error=err,
                                span_id=sp.span_id,
                                temperature=temperature,
                                max_tokens=max_tokens,
                                reasoning_effort=str(payload.get("reasoning_effort", "none")),
                            )
                        for line in resp.iter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            raw_ev = line[5:].strip()
                            if raw_ev == "[DONE]":
                                break
                            try:
                                ev = json.loads(raw_ev)
                            except Exception:
                                continue
                            if ev.get("usage"):
                                u = ev["usage"]
                            for choice in ev.get("choices") or []:
                                delta = (choice.get("delta") or {}).get("content") or ""
                                if delta:
                                    if ttft_ms is None:
                                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                                    chunks.append(delta)
                                    assert on_token is not None
                                    on_token(delta)
                                if choice.get("finish_reason"):
                                    finish = str(choice["finish_reason"])
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    content = "".join(chunks).strip()
                else:
                    resp = self._session().post(url, headers=headers, json=payload, timeout=timeout)
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status_code != 200:
                        err = f"HTTP {resp.status_code}: {resp.text[:160]}"
                        sp.set_status("error")
                        sp.set_attributes(http_status=resp.status_code, ok=False, error=err)
                        sp.set_outputs(ok=False, http_status=resp.status_code, error=err)
                        return "", CallTelemetry(
                            provider="sarvam",
                            model=model,
                            role=role,
                            wall_ms=round(wall_ms, 1),
                            total_attempt_wall_ms=round(wall_ms, 1),
                            ok=False,
                            error=err,
                            span_id=sp.span_id,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            reasoning_effort=str(payload.get("reasoning_effort", "none")),
                        )
                    data = resp.json()
                    ch = data["choices"][0]
                    content = (ch["message"].get("content") or "").strip()
                    finish = ch.get("finish_reason") or "stop"
                    u = data.get("usage") or {}
                pt = int(u.get("prompt_tokens") or 0)
                ct = int(u.get("completion_tokens") or 0)
                rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                pin, pout = PROD_PRICE_PER_M.get(model, (0.20, 0.60))
                prompt_usd = (pt * pin) / 1_000_000.0
                comp_usd = (ct * pout) / 1_000_000.0
                usd = prompt_usd + comp_usd
                self.ledger.update(f"{model}:none", wall_ms, 0.0, ct, wall_ms)
                extra_attrs: dict[str, Any] = {}
                if ttft_ms is not None:
                    extra_attrs["ttft_ms"] = round(ttft_ms, 1)
                sp.set_attributes(
                    http_status=200,
                    ok=True,
                    finish_reason=finish,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    reasoning_tokens=rt,
                    equiv_usd=round(usd, 7),
                    **extra_attrs,
                )
                sp.set_outputs(
                    content=_sanitize_text_for_trace(content),
                    finish_reason=finish,
                    http_status=200,
                    ok=True,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    reasoning_tokens=rt,
                    prompt_cost=round(prompt_usd, 7),
                    completion_cost=round(comp_usd, 7),
                    equiv_usd=round(usd, 7),
                    **extra_attrs,
                )
                return content, CallTelemetry(
                    provider="sarvam",
                    model=model,
                    role=role,
                    wall_ms=round(wall_ms, 1),
                    total_attempt_wall_ms=round(wall_ms, 1),
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    reasoning_tokens=rt,
                    equiv_usd=round(usd, 7),
                    ok=True,
                    finish_reason=finish,
                    span_id=sp.span_id,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    reasoning_effort=str(payload.get("reasoning_effort", "none")),
                )
            except Exception as exc:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                err = str(exc)[:160]
                sp.set_error(err)
                sp.set_attributes(ok=False)
                sp.set_outputs(ok=False, error=err)
                return "", CallTelemetry(
                    provider="sarvam",
                    model=model,
                    role=role,
                    wall_ms=round(wall_ms, 1),
                    total_attempt_wall_ms=round(wall_ms, 1),
                    ok=False,
                    error=err,
                    span_id=sp.span_id,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    reasoning_effort=str(payload.get("reasoning_effort", "none")),
                )

    def call_llm_chat(
        self,
        tier: Literal["fast", "reason", "verifier", "adjudicator", "hedge"],
        messages: list[dict[str, Any]],
        *,
        role: str = "primary",
        max_completion_tokens: int = 240,
        temperature: float = 0.0,
        timeout: float = 12.0,
        prefer_sarvam: bool = False,
    ) -> tuple[str, CallTelemetry]:
        """Unified text LLM router: Groq primary (fast) -> instant 0-sleep Sarvam AI failover on 429/error."""
        groq_map: dict[str, tuple[str, str | None]] = {
            "fast": ("qwen/qwen3.8-27b", "none"),
            "verifier": ("qwen/qwen3.8-27b", "none"),
            "adjudicator": ("qwen/qwen3.8-27b", "none"),
            "reason": ("openai/gpt-oss-120b", "low"),
            "hedge": ("openai/gpt-oss-20b", "low"),
        }
        sarvam_map: dict[str, str] = {
            "fast": self._settings.sarvam_fast_model,
            "verifier": self._settings.sarvam_fast_model,
            "adjudicator": self._settings.sarvam_fast_model,
            "hedge": self._settings.sarvam_fast_model,
            "reason": self._settings.sarvam_reason_model,
        }

        use_sarvam_first = (
            prefer_sarvam
            or self._settings.llm_primary_provider == "sarvam"
            or not self.groq_configured()
        )
        g_model, g_effort = groq_map[tier]
        s_model = sarvam_map[tier]

        if use_sarvam_first and self.sarvam_configured():
            ans, tel = self.call_sarvam_chat(
                s_model,
                messages,
                role=role,
                max_tokens=max_completion_tokens,
                temperature=temperature,
                timeout=timeout,
            )
            if (not tel.ok or not ans) and self.groq_configured() and not prefer_sarvam:
                log_event(
                    "provider.router",
                    "sarvam_failover_to_groq",
                    level=logging.WARNING,
                    tier=tier,
                    role=role,
                    error=tel.error[:120],
                )
                return self.call_groq_chat(
                    g_model,
                    messages,
                    role=role,
                    reasoning_effort=g_effort,
                    max_completion_tokens=max_completion_tokens,
                    temperature=temperature,
                    timeout=timeout,
                    fail_fast_on_429=False,
                )
            return ans, tel

        if self.groq_configured():
            ans, tel = self.call_groq_chat(
                g_model,
                messages,
                role=role,
                reasoning_effort=g_effort,
                max_completion_tokens=max_completion_tokens,
                temperature=temperature,
                timeout=timeout,
                fail_fast_on_429=self.sarvam_configured(),
            )
            if (not tel.ok or not ans) and self.sarvam_configured():
                log_event(
                    "provider.router",
                    "groq_failover_to_sarvam",
                    level=logging.WARNING,
                    tier=tier,
                    role=role,
                    retries_429=tel.retries_429,
                    error=tel.error[:120],
                )
                fb_ans, fb_tel = self.call_sarvam_chat(
                    s_model,
                    messages,
                    role=role,
                    max_tokens=max_completion_tokens,
                    temperature=temperature,
                    timeout=timeout,
                )
                # Preserve Groq 429 count so telemetry tracks hidden failovers without failing the turn.
                if tel.retries_429:
                    fb_tel = fb_tel.model_copy(update={"retries_429": fb_tel.retries_429 + tel.retries_429})
                return fb_ans, fb_tel
            return ans, tel

        return "", CallTelemetry(
            provider="none",
            model=s_model,
            role=role,
            ok=False,
            error="No LLM provider configured",
        )

    def call_vision_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        role: str = "primary",
        max_tokens: int = 280,
        timeout: float = 15.0,
        model_override: str | None = None,
        prefer_groq_primary: bool = False,
        fail_fast_on_429: bool = True,
        on_token: Callable[[str], None] | None = None,
    ) -> tuple[str, CallTelemetry]:
        """Unified multimodal vision router:
        - Quick read (prefer_groq_primary=True): Groq qwen3.8-27b (free, fail-fast 429) -> Sarvam 1214 -> Sarvam 1017.
        - Heavy image (default): Sarvam 1214 (std, ₹14/₹55) -> Sarvam 1017 (std) -> Groq qwen3.8-27b last resort.
        Supports optional SSE token streaming via `on_token`; only fails over if zero tokens were emitted.
        """
        primary_model = model_override or self._settings.sarvam_vision_model
        fallback_model = self._settings.sarvam_vision_fallback_model
        emitted_any = False

        def _guarded_token(delta: str) -> None:
            nonlocal emitted_any
            emitted_any = True
            assert on_token is not None
            on_token(delta)

        stream_cb = _guarded_token if on_token is not None else None

        if prefer_groq_primary and model_override is None and self.groq_configured():
            ans, tel = self.call_groq_chat(
                "qwen/qwen3.8-27b",
                messages,
                role=role,
                reasoning_effort="none",
                max_completion_tokens=max_tokens,
                timeout=timeout,
                fail_fast_on_429=fail_fast_on_429,
            )
            if tel.ok and ans:
                return ans, tel
            if not self.sarvam_configured():
                return ans, tel
            log_event(
                "provider.vision",
                "groq_vision_failover_to_sarvam",
                level=logging.WARNING,
                role=role,
                retries_429=tel.retries_429,
                sarvam_model=primary_model,
                error=tel.error[:120],
            )
            fb_ans, fb_tel = self.call_sarvam_chat(
                primary_model,
                messages,
                role=role,
                max_tokens=max_tokens,
                timeout=timeout,
                on_token=stream_cb,
            )
            if tel.retries_429:
                fb_tel = fb_tel.model_copy(update={"retries_429": fb_tel.retries_429 + tel.retries_429})
            if (fb_tel.ok and fb_ans) or emitted_any:
                return fb_ans, fb_tel
            if fallback_model and fallback_model != primary_model:
                fb2_ans, fb2_tel = self.call_sarvam_chat(
                    fallback_model,
                    messages,
                    role=role,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    on_token=stream_cb,
                )
                if tel.retries_429:
                    fb2_tel = fb2_tel.model_copy(update={"retries_429": fb2_tel.retries_429 + tel.retries_429})
                return fb2_ans, fb2_tel
            return fb_ans, fb_tel

        if self.sarvam_configured():
            ans, tel = self.call_sarvam_chat(
                primary_model,
                messages,
                role=role,
                max_tokens=max_tokens,
                timeout=timeout,
                on_token=stream_cb,
            )
            if (tel.ok and ans) or emitted_any:
                return ans, tel

            if model_override is None and fallback_model and fallback_model != primary_model:
                log_event(
                    "provider.vision",
                    "sarvam_vision_primary_failover",
                    level=logging.WARNING,
                    role=role,
                    primary_model=primary_model,
                    fallback_model=fallback_model,
                    error=tel.error[:120],
                )
                ans, tel = self.call_sarvam_chat(
                    fallback_model,
                    messages,
                    role=role,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    on_token=stream_cb,
                )
                if (tel.ok and ans) or emitted_any:
                    return ans, tel

            if self.groq_configured():
                log_event(
                    "provider.vision",
                    "sarvam_vision_failover_to_groq",
                    level=logging.WARNING,
                    role=role,
                    error=tel.error[:120],
                )
                return self.call_groq_chat(
                    "qwen/qwen3.8-27b",
                    messages,
                    role=role,
                    reasoning_effort="none",
                    max_completion_tokens=max_tokens,
                    timeout=timeout,
                    fail_fast_on_429=fail_fast_on_429,
                )
            return ans, tel

        if self.groq_configured():
            return self.call_groq_chat(
                "qwen/qwen3.8-27b",
                messages,
                role=role,
                reasoning_effort="none",
                max_completion_tokens=max_tokens,
                timeout=timeout,
                fail_fast_on_429=fail_fast_on_429,
            )

        return "", CallTelemetry(
            provider="none",
            model=primary_model,
            role=role,
            ok=False,
            error="No vision provider configured",
        )

    def call_prompt_guard(self, text: str, timeout: float = 5.0) -> tuple[float, CallTelemetry]:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self._settings.groq_api_key}", "Content-Type": "application/json"}
        payload = sanitize_groq_payload(
            {
                "model": "meta-llama/llama-prompt-guard-2-22m",
                "messages": [{"role": "user", "content": text[:1500]}],
            }
        )
        with trace_span(
            "provider.groq",
            "prompt_guard_remote",
            attributes={"model": "meta-llama/llama-prompt-guard-2-22m", "text_len": len(text or "")},
            inputs={"model": "meta-llama/llama-prompt-guard-2-22m", "text_len": len(text or ""), "text_preview": _sanitize_text_for_trace(text, max_chars=300)},
        ) as sp:
            t0 = time.perf_counter()
            try:
                resp = self._session().post(url, headers=headers, json=payload, timeout=timeout)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    sp.set_status("error")
                    sp.set_attributes(http_status=resp.status_code, ok=False)
                    sp.set_outputs(http_status=resp.status_code, ok=False, error=f"HTTP {resp.status_code}")
                    return 0.0, CallTelemetry(
                        provider="groq",
                        model="meta-llama/llama-prompt-guard-2-22m",
                        role="security_guard",
                        wall_ms=round(wall_ms, 1),
                        total_attempt_wall_ms=round(wall_ms, 1),
                        ok=False,
                        error=f"HTTP {resp.status_code}",
                        span_id=sp.span_id,
                    )
                data = resp.json()
                prob = float((data["choices"][0]["message"].get("content") or "0.0").strip())
                pt = int((data.get("usage") or {}).get("prompt_tokens") or 0)
                usd = round(pt * 0.02 / 1_000_000.0, 7)
                sp.set_attributes(http_status=200, ok=True, prompt_tokens=pt, malicious_prob=round(prob, 4), equiv_usd=usd)
                sp.set_outputs(http_status=200, ok=True, prompt_tokens=pt, malicious_prob=round(prob, 4), equiv_usd=usd)
                return prob, CallTelemetry(
                    provider="groq",
                    model="meta-llama/llama-prompt-guard-2-22m",
                    role="security_guard",
                    wall_ms=round(wall_ms, 1),
                    total_attempt_wall_ms=round(wall_ms, 1),
                    prompt_tokens=pt,
                    completion_tokens=1,
                    equiv_usd=usd,
                    ok=True,
                    span_id=sp.span_id,
                )
            except Exception as exc:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                err = str(exc)[:120]
                sp.set_error(err)
                sp.set_attributes(ok=False)
                sp.set_outputs(ok=False, error=err)
                return 0.0, CallTelemetry(
                    provider="groq",
                    model="meta-llama/llama-prompt-guard-2-22m",
                    role="security_guard",
                    wall_ms=round(wall_ms, 1),
                    total_attempt_wall_ms=round(wall_ms, 1),
                    ok=False,
                    error=err,
                    span_id=sp.span_id,
                )

    def call_deepgram_stt(
        self,
        audio_bytes: bytes,
        *,
        content_type: str = "audio/wav",
        language: str | None = "en",
        keyterms: list[str] | None = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        """Call Deepgram Nova-3 pre-recorded REST endpoint with optional KB keyterms."""
        if not self.deepgram_configured():
            raise RuntimeError("Deepgram API key not configured")
        url = f"{self._settings.deepgram_base_url.rstrip('/')}/v1/listen"
        clean_mime = (content_type or "audio/wav").split(";")[0].strip() or "audio/wav"
        headers = {
            "Authorization": f"Token {self._settings.deepgram_api_key.strip()}",
            "Content-Type": clean_mime,
        }
        params: list[tuple[str, str]] = [
            ("model", self._settings.deepgram_stt_model),
            ("smart_format", "true"),
            ("punctuate", "true"),
            ("language", language if language else "multi"),
        ]
        if keyterms and language in ("en", None):
            for term in keyterms[:25]:
                clean_term = term.strip()
                if clean_term and len(clean_term) <= 48:
                    params.append(("keyterm", clean_term))

        with trace_span(
            "provider.deepgram",
            "stt.nova3",
            attributes={
                "model": self._settings.deepgram_stt_model,
                "bytes": len(audio_bytes),
                "content_type": clean_mime,
                "language": language or "multi",
                "keyterm_count": len(keyterms or []),
            },
        ) as sp:
            resp = self._session().post(url, params=params, headers=headers, content=audio_bytes, timeout=timeout)
            if resp.status_code != 200:
                err = f"Deepgram STT HTTP {resp.status_code}: {resp.text[:200]}"
                sp.set_error(err)
                sp.set_attributes(http_status=resp.status_code, ok=False)
                raise RuntimeError(err)
            body = resp.json()
            meta = body.get("metadata") or {}
            channels = (body.get("results") or {}).get("channels") or []
            alt = (channels[0].get("alternatives") or [{}])[0] if channels else {}
            text = str(alt.get("transcript") or "").strip()
            conf = float(alt.get("confidence") or 0.0)
            duration = float(meta.get("duration") or 0.0)
            detected_lang = str(
                (channels[0].get("detected_language") if channels else "") or language or "en"
            ).strip().lower()[:12]
            sp.set_attributes(
                http_status=200,
                ok=True,
                duration_s=round(duration, 2),
                confidence=round(conf, 4),
                text_len=len(text),
            )
            return {
                "text": text,
                "confidence": conf,
                "duration": duration,
                "language": detected_lang,
                "words": alt.get("words") or [],
                "request_id": meta.get("request_id") or resp.headers.get("dg-request-id") or "",
                "model": self._settings.deepgram_stt_model,
            }

    def call_groq_stt_verbose(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "speech.wav",
        content_type: str = "audio/wav",
        model: str = "whisper-large-v3-turbo",
        language: str | None = "en",
        prompt: str | None = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        """Call Groq OpenAI-compatible audio transcription endpoint with verbose_json metadata."""
        if not self.groq_configured():
            raise RuntimeError("Groq API key not configured")
        url = "https://api.groq.com/openai/v1/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self._settings.groq_api_key}"}
        clean_mime = (content_type or "audio/wav").split(";")[0].strip() or "audio/wav"
        files = {"file": (filename, audio_bytes, clean_mime)}
        data: dict[str, str] = {
            "model": model,
            "response_format": "verbose_json",
            "temperature": "0",
        }
        if language:
            data["language"] = language
        if prompt:
            data["prompt"] = prompt[:800]

        with trace_span(
            "provider.groq",
            f"stt.{model}",
            attributes={"model": model, "bytes": len(audio_bytes), "content_type": clean_mime, "language": language or "auto"},
        ) as sp:
            last_err = ""
            for attempt in range(2):
                resp = self._session().post(url, headers=headers, files=files, data=data, timeout=timeout)
                if resp.status_code == 200:
                    body = resp.json()
                    sp.set_attributes(http_status=200, ok=True, attempt=attempt + 1)
                    return body if isinstance(body, dict) else {"text": str(body)}
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                    retry_hdr = resp.headers.get("retry-after")
                    try:
                        delay = min(max(float(retry_hdr), 0.2), 1.2) if retry_hdr else 0.45
                    except ValueError:
                        delay = 0.45
                    log_event("provider.groq", "stt_retry", level=logging.WARNING, model=model, http_status=resp.status_code, delay_s=delay)
                    time.sleep(delay)
                    continue
                sp.set_error(last_err)
                sp.set_attributes(http_status=resp.status_code, ok=False)
                raise RuntimeError(last_err)
            sp.set_error(last_err or "Groq STT failed")
            raise RuntimeError(last_err or "Groq STT failed")

    def call_groq_stt(
        self,
        audio_bytes: bytes,
        filename: str = "audio.webm",
        content_type: str = "audio/webm",
        *,
        language: str | None = "en",
        kb_titles: list[str] | None = None,
        hint: str | None = None,
    ) -> tuple[str, STTTelemetry]:
        """Run adaptive STT (WAV DSP -> Deepgram Nova-3 -> Groq Turbo -> Groq Large v3)."""
        from app.audio.stt import AdaptiveSTTEngine

        return AdaptiveSTTEngine(self).transcribe(
            audio_bytes,
            filename=filename,
            content_type=content_type,
            language=language,
            kb_titles=kb_titles,
            hint=hint,
        )

    def _finish_router_span(
        self,
        sp: Any,
        *,
        provider: str,
        model: str,
        signals: ControlPlaneSignals,
        wall_ms: float,
        equiv_usd: float,
        eval_ms: float | None = None,
        input_tokens: int = 0,
    ) -> CallTelemetry:
        out_payload: dict[str, Any] = {
            "http_status": 200,
            "ok": True,
            "fallback_used": False,
            "high_risk": round(signals.high_risk, 4),
            "irreducible_ambiguity": round(signals.irreducible_ambiguity, 4),
            "needs_calc": round(signals.needs_calc, 4),
            "needs_web": round(signals.needs_web, 4),
            "needs_kb": round(signals.needs_kb, 4),
            "trap_risk": round(signals.trap_risk, 4),
            "complexity_score": signals.complexity_score,
            "router_entropy": signals.router_entropy,
            "complexity_choice": signals.complexity_choice,
            "complexity_probs": signals.complexity_probs,
            "is_incoherent": round(signals.is_incoherent, 4),
            "needs_camera": round(signals.needs_camera, 4),
            "vision_route": signals.vision_route,
            "selected_tools": [t.value for t in signals.selected_tools],
            "equiv_usd": round(equiv_usd, 7),
        }
        if eval_ms is not None:
            out_payload["eval_time_ms"] = round(eval_ms, 2)
        if input_tokens:
            out_payload["input_tokens"] = input_tokens
        sp.set_attributes(**out_payload)
        sp.set_outputs(**out_payload)
        return CallTelemetry(
            provider=provider,
            model=model,
            role="router",
            wall_ms=round(wall_ms, 1),
            total_attempt_wall_ms=round(wall_ms, 1),
            prompt_tokens=input_tokens,
            equiv_usd=round(equiv_usd, 7),
            ok=True,
            span_id=sp.span_id,
        )

    def call_clef(
        self,
        query: str,
        *,
        input_mode: InputMode = InputMode.TEXT,
        has_captured_frame: bool = False,
        stt: STTTelemetry | None = None,
        kb_titles: list[str] | None = None,
        timeout: float = 6.0,
    ) -> tuple[ControlPlaneSignals, CallTelemetry]:
        url = f"https://api.cloudflare.com/client/v4/accounts/{self._settings.cloudflare_account_id}/ai/run/@cf/cloudflare/clef-omni"
        headers = {"Authorization": f"Bearer {self._settings.cloudflare_api_token}", "Content-Type": "application/json"}
        state_obj, questions = _build_router_state_and_questions(
            query,
            input_mode=input_mode,
            has_captured_frame=has_captured_frame,
            stt=stt,
            kb_titles=kb_titles,
            compact=False,
        )
        with trace_span(
            "provider.clef",
            "decision_route",
            attributes={
                "model": "@cf/cloudflare/clef-omni",
                "input_mode": input_mode.value,
                "has_captured_frame": has_captured_frame,
                "question_count": len(questions),
            },
            inputs={
                "provider": "cloudflare",
                "model": "@cf/cloudflare/clef-omni",
                "state": {**state_obj, "user_query": _sanitize_text_for_trace(query, max_chars=800)},
                "question_names": list(questions.keys()),
                "question_count": len(questions),
            },
        ) as sp:
            t0 = time.perf_counter()
            try:
                resp = self._session().post(
                    url,
                    headers=headers,
                    json={"model": "clef-omni", "state": state_obj, "questions": questions},
                    timeout=timeout,
                )
                wall_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    err = f"HTTP {resp.status_code}"
                    sp.set_status("fallback")
                    sp.set_attributes(http_status=resp.status_code, ok=False, fallback_used=True, error=err)
                    sp.set_outputs(ok=False, http_status=resp.status_code, fallback_used=True, error=err)
                    return self._fallback_signals(query), CallTelemetry(
                        provider="cloudflare",
                        model="@cf/cloudflare/clef-omni",
                        role="router",
                        wall_ms=round(wall_ms, 1),
                        total_attempt_wall_ms=round(wall_ms, 1),
                        ok=False,
                        error=err,
                        span_id=sp.span_id,
                    )
                ans = (resp.json().get("result") or {}).get("answers") or {}
                signals = _parse_decision_answers(ans)
                return signals, self._finish_router_span(
                    sp,
                    provider="cloudflare",
                    model="@cf/cloudflare/clef-omni",
                    signals=signals,
                    wall_ms=wall_ms,
                    equiv_usd=CLEF_EQUIV_USD,
                )
            except Exception as exc:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                err = str(exc)[:120]
                sp.set_status("fallback")
                sp.set_attributes(ok=False, fallback_used=True, error=err)
                sp.set_outputs(ok=False, fallback_used=True, error=err)
                return self._fallback_signals(query), CallTelemetry(
                    provider="cloudflare",
                    model="@cf/cloudflare/clef-omni",
                    role="router",
                    wall_ms=round(wall_ms, 1),
                    total_attempt_wall_ms=round(wall_ms, 1),
                    ok=False,
                    error=err,
                    span_id=sp.span_id,
                )

    def call_drex(
        self,
        query: str,
        *,
        input_mode: InputMode = InputMode.TEXT,
        has_captured_frame: bool = False,
        stt: STTTelemetry | None = None,
        kb_titles: list[str] | None = None,
        timeout: float = 6.0,
    ) -> tuple[ControlPlaneSignals, CallTelemetry]:
        url = f"{self._settings.nace_base_url.rstrip('/')}/v1/systemone"
        headers = {
            "Authorization": f"Bearer {self._settings.nace_api_key.strip()}",
            "Content-Type": "application/json",
            "X-Nace-Legend": "array",
        }
        state_obj, questions = _build_router_state_and_questions(
            query,
            input_mode=input_mode,
            has_captured_frame=has_captured_frame,
            stt=stt,
            kb_titles=kb_titles,
            compact=True,
        )
        model = self._settings.drex_model
        with trace_span(
            "provider.nace_drex",
            "decision_route",
            attributes={"model": model, "input_mode": input_mode.value, "has_captured_frame": has_captured_frame, "question_count": len(questions)},
            inputs={"provider": "nace_drex", "model": model, "state": {**state_obj, "user_query": _sanitize_text_for_trace(query, max_chars=800)}, "question_names": list(questions.keys())},
        ) as sp:
            t0 = time.perf_counter()
            try:
                resp = self._session().post(
                    url,
                    headers=headers,
                    json={"model": model, "state": state_obj, "questions": questions},
                    timeout=timeout,
                )
                wall_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    err = f"HTTP {resp.status_code}"
                    sp.set_status("fallback")
                    sp.set_attributes(http_status=resp.status_code, ok=False, fallback_used=True, error=err)
                    sp.set_outputs(ok=False, http_status=resp.status_code, fallback_used=True, error=err)
                    return self._fallback_signals(query), CallTelemetry(
                        provider="nace_drex",
                        model=model,
                        role="router",
                        wall_ms=round(wall_ms, 1),
                        total_attempt_wall_ms=round(wall_ms, 1),
                        ok=False,
                        error=err,
                        span_id=sp.span_id,
                    )
                body = resp.json()
                ans = body.get("answers") or {}
                in_tok = int((body.get("usage") or {}).get("input_tokens") or 0)
                eval_ms = float(body.get("evaluation_time_ms") or 0.0)
                pin, _ = PROD_PRICE_PER_M.get(model, (0.035, 0.0))
                usd = (in_tok * pin) / 1_000_000.0 if in_tok else DREX_EQUIV_USD
                signals = _parse_decision_answers(ans)
                return signals, self._finish_router_span(
                    sp,
                    provider="nace_drex",
                    model=str(body.get("model") or model),
                    signals=signals,
                    wall_ms=wall_ms,
                    equiv_usd=usd,
                    eval_ms=eval_ms,
                    input_tokens=in_tok,
                )
            except Exception as exc:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                err = str(exc)[:120]
                sp.set_status("fallback")
                sp.set_attributes(ok=False, fallback_used=True, error=err)
                sp.set_outputs(ok=False, fallback_used=True, error=err)
                return self._fallback_signals(query), CallTelemetry(
                    provider="nace_drex",
                    model=model,
                    role="router",
                    wall_ms=round(wall_ms, 1),
                    total_attempt_wall_ms=round(wall_ms, 1),
                    ok=False,
                    error=err,
                    span_id=sp.span_id,
                )

    def call_sarvam_clef(
        self,
        query: str,
        *,
        input_mode: InputMode = InputMode.TEXT,
        has_captured_frame: bool = False,
        stt: STTTelemetry | None = None,
        kb_titles: list[str] | None = None,
        timeout: float = 6.0,
    ) -> tuple[ControlPlaneSignals, CallTelemetry]:
        url = f"{self._settings.sarvam_base_url.rstrip('/')}/systemone"
        headers = {
            "Authorization": f"Bearer {self._settings.sarvam_api_key.strip()}",
            "Content-Type": "application/json",
        }
        state_obj, questions = _build_router_state_and_questions(
            query,
            input_mode=input_mode,
            has_captured_frame=has_captured_frame,
            stt=stt,
            kb_titles=kb_titles,
            compact=False,
        )
        with trace_span(
            "provider.sarvam",
            "decision_route",
            attributes={"model": "clef", "input_mode": input_mode.value, "has_captured_frame": has_captured_frame, "question_count": len(questions)},
            inputs={"provider": "sarvam", "model": "clef", "state": {**state_obj, "user_query": _sanitize_text_for_trace(query, max_chars=800)}, "question_names": list(questions.keys())},
        ) as sp:
            t0 = time.perf_counter()
            try:
                resp = self._session().post(
                    url,
                    headers=headers,
                    json={"model": "clef", "state": state_obj, "questions": questions},
                    timeout=timeout,
                )
                wall_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    err = f"HTTP {resp.status_code}"
                    sp.set_status("fallback")
                    sp.set_attributes(http_status=resp.status_code, ok=False, fallback_used=True, error=err)
                    sp.set_outputs(ok=False, http_status=resp.status_code, fallback_used=True, error=err)
                    return self._fallback_signals(query), CallTelemetry(
                        provider="sarvam",
                        model="clef",
                        role="router",
                        wall_ms=round(wall_ms, 1),
                        total_attempt_wall_ms=round(wall_ms, 1),
                        ok=False,
                        error=err,
                        span_id=sp.span_id,
                    )
                body = resp.json()
                ans = body.get("answers") or {}
                in_tok = int((body.get("usage") or {}).get("input_tokens") or 0)
                pin, _ = PROD_PRICE_PER_M.get("clef", (0.21, 0.0))
                usd = (in_tok * pin) / 1_000_000.0 if in_tok else CLEF_EQUIV_USD
                signals = _parse_decision_answers(ans)
                return signals, self._finish_router_span(
                    sp,
                    provider="sarvam",
                    model="clef",
                    signals=signals,
                    wall_ms=wall_ms,
                    equiv_usd=usd,
                    input_tokens=in_tok,
                )
            except Exception as exc:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                err = str(exc)[:120]
                sp.set_status("fallback")
                sp.set_attributes(ok=False, fallback_used=True, error=err)
                sp.set_outputs(ok=False, fallback_used=True, error=err)
                return self._fallback_signals(query), CallTelemetry(
                    provider="sarvam",
                    model="clef",
                    role="router",
                    wall_ms=round(wall_ms, 1),
                    total_attempt_wall_ms=round(wall_ms, 1),
                    ok=False,
                    error=err,
                    span_id=sp.span_id,
                )

    def call_decision_router(
        self,
        query: str,
        *,
        input_mode: InputMode = InputMode.TEXT,
        has_captured_frame: bool = False,
        stt: STTTelemetry | None = None,
        kb_titles: list[str] | None = None,
        timeout: float = 6.0,
    ) -> tuple[ControlPlaneSignals, CallTelemetry]:
        """Dispatch Stage-1 routing based on DECISION_PROVIDER with ordered cross-provider failover."""
        pref = self._settings.decision_provider
        order: list[str] = [pref, *[p for p in ("cf_clef", "drex", "sarvam_clef") if p != pref]]
        fn_map = {
            "cf_clef": (self.cloudflare_configured, self.call_clef),
            "drex": (self.drex_configured, self.call_drex),
            "sarvam_clef": (self.sarvam_configured, self.call_sarvam_clef),
        }
        last_result: tuple[ControlPlaneSignals, CallTelemetry] | None = None
        for name in order:
            is_ok, fn = fn_map[name]
            if not is_ok():
                continue
            sig, tel = fn(
                query,
                input_mode=input_mode,
                has_captured_frame=has_captured_frame,
                stt=stt,
                kb_titles=kb_titles,
                timeout=timeout,
            )
            if tel.ok and not sig.fallback_used:
                return sig, tel
            last_result = (sig, tel)
            log_event("provider.router", "decision_router_failover", level=logging.WARNING, failed=name, error=tel.error[:120])

        if last_result is not None:
            return last_result
        return self._fallback_signals(query), CallTelemetry(
            provider="none",
            model="fallback",
            role="router",
            ok=False,
            error="No decision router configured",
        )

    @staticmethod
    def _fallback_signals(query: str) -> ControlPlaneSignals:
        q = query.lower()
        hr = 0.8 if any(w in q for w in ("ibuprofen", "advil", "tylenol", "nyquil", "warfarin", "bleach", "battery", "stroke")) else 0.1
        return ControlPlaneSignals(
            high_risk=hr,
            complexity_score=0.5,
            router_entropy=0.7,
            fallback_used=True,
        )

    def call_firecrawl_search(
        self,
        query: str,
        *,
        max_results: int = 2,
        use_cache: bool = True,
        timeout: float = 6.0,
    ) -> tuple[list[dict[str, str]], CallTelemetry]:
        """Firecrawl /v2/search with explicit instant lane + highlights=true + 60s sliding-window limiter."""
        cache_key = f"firecrawl:instant:{max_results}:{query.strip().lower()}"
        now = time.monotonic()
        with trace_span(
            "provider.firecrawl",
            "web_search",
            attributes={"lane": "instant", "highlights": True, "max_results": max_results},
            inputs={"query": _sanitize_text_for_trace(query, max_chars=500), "max_results": max_results, "use_cache": use_cache},
        ) as sp:
            if use_cache:
                with self._cache_lock:
                    entry = self._search_cache.get(cache_key)
                    if entry is not None and entry[1] > now:
                        sp.set_attributes(cache_hit=True, result_count=len(entry[0]), ok=True, equiv_usd=0.0)
                        sp.set_outputs(cache_hit=True, ok=True, result_count=len(entry[0]), results=entry[0], equiv_usd=0.0)
                        return entry[0], CallTelemetry(
                            provider="firecrawl",
                            model="firecrawl-instant-cache",
                            role="web_search",
                            wall_ms=0.5,
                            total_attempt_wall_ms=0.5,
                            equiv_usd=0.0,
                            ok=True,
                            span_id=sp.span_id,
                        )

            if not self._acquire_firecrawl_slot():
                sp.set_status("fallback")
                sp.set_attributes(cache_hit=False, ok=False, result_count=0, error="rate_limit_bucket_exhausted")
                sp.set_outputs(cache_hit=False, ok=False, result_count=0, results=[], error="rate_limit_bucket_exhausted")
                return [], CallTelemetry(
                    provider="firecrawl",
                    model="firecrawl-instant",
                    role="web_search",
                    wall_ms=0.1,
                    total_attempt_wall_ms=0.1,
                    ok=False,
                    error="rate_limit_bucket_exhausted",
                    span_id=sp.span_id,
                )

            url = f"{self._settings.firecrawl_base_url.rstrip('/')}/v2/search"
            headers = {
                "Authorization": f"Bearer {self._settings.firecrawl_api_key.strip()}",
                "Content-Type": "application/json",
            }
            payload = {
                "query": query,
                "limit": max_results,
                "sources": ["web"],
                "lane": "instant",
                "highlights": True,
            }
            t0 = time.perf_counter()
            try:
                resp = self._session().post(url, headers=headers, json=payload, timeout=timeout)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    err = f"HTTP {resp.status_code}"
                    sp.set_status("fallback" if resp.status_code in (402, 429) else "error")
                    sp.set_attributes(cache_hit=False, http_status=resp.status_code, ok=False, result_count=0, error=err)
                    sp.set_outputs(cache_hit=False, http_status=resp.status_code, ok=False, result_count=0, results=[], error=err)
                    return [], CallTelemetry(
                        provider="firecrawl",
                        model="firecrawl-instant",
                        role="web_search",
                        wall_ms=round(wall_ms, 1),
                        total_attempt_wall_ms=round(wall_ms, 1),
                        ok=False,
                        error=err,
                        retries_429=1 if resp.status_code == 429 else 0,
                        span_id=sp.span_id,
                    )
                body = resp.json()
                data = body.get("data")
                raw_web = data.get("web", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
                results = [
                    {
                        "title": str(item.get("title", ""))[:90],
                        "url": str(item.get("url", ""))[:180],
                        "content": _clean_search_snippet(
                            str(item.get("markdown") or item.get("description") or item.get("snippet") or ""),
                            max_chars=650,
                        ),
                    }
                    for item in raw_web[:max_results]
                    if isinstance(item, dict)
                ]
                credits_used = float(body.get("creditsUsed") or 2.0)
                equiv_usd = round((credits_used / 2.0) * FIRECRAWL_EQUIV_USD, 7)
                if results:
                    with self._cache_lock:
                        expired = [k for k, (_, exp) in self._search_cache.items() if exp <= now]
                        for k in expired:
                            del self._search_cache[k]
                        self._search_cache[cache_key] = (results, now + 90.0)
                sp.set_attributes(cache_hit=False, http_status=200, ok=True, result_count=len(results), credits_used=credits_used, equiv_usd=equiv_usd)
                sp.set_outputs(cache_hit=False, http_status=200, ok=True, result_count=len(results), results=results, equiv_usd=equiv_usd)
                return results, CallTelemetry(
                    provider="firecrawl",
                    model="firecrawl-instant",
                    role="web_search",
                    wall_ms=round(wall_ms, 1),
                    total_attempt_wall_ms=round(wall_ms, 1),
                    equiv_usd=equiv_usd,
                    ok=True,
                    span_id=sp.span_id,
                )
            except Exception as exc:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                err = str(exc)[:120]
                sp.set_error(err)
                sp.set_attributes(cache_hit=False, ok=False, result_count=0)
                sp.set_outputs(cache_hit=False, ok=False, error=err, result_count=0, results=[])
                return [], CallTelemetry(
                    provider="firecrawl",
                    model="firecrawl-instant",
                    role="web_search",
                    wall_ms=round(wall_ms, 1),
                    total_attempt_wall_ms=round(wall_ms, 1),
                    ok=False,
                    error=err,
                    span_id=sp.span_id,
                )

    def call_tavily(
        self,
        query: str,
        *,
        depth: str = "fast",
        max_results: int = 2,
        use_cache: bool = True,
    ) -> tuple[list[dict[str, str]], CallTelemetry]:
        cache_key = f"tavily:{depth}:{max_results}:{query.strip().lower()}"
        now = time.monotonic()
        with trace_span(
            "provider.tavily",
            "web_search",
            attributes={"depth": depth, "max_results": max_results},
            inputs={"query": _sanitize_text_for_trace(query, max_chars=500), "depth": depth, "max_results": max_results, "use_cache": use_cache},
        ) as sp:
            if use_cache:
                with self._cache_lock:
                    entry = self._search_cache.get(cache_key)
                    if entry is not None and entry[1] > now:
                        sp.set_attributes(cache_hit=True, result_count=len(entry[0]), ok=True, equiv_usd=0.0)
                        sp.set_outputs(cache_hit=True, ok=True, result_count=len(entry[0]), results=entry[0], equiv_usd=0.0)
                        return entry[0], CallTelemetry(
                            provider="tavily",
                            model=f"tavily-{depth}-cache",
                            role="web_search",
                            wall_ms=0.5,
                            total_attempt_wall_ms=0.5,
                            equiv_usd=0.0,
                            ok=True,
                            span_id=sp.span_id,
                        )

            url = "https://api.tavily.com/search"
            payload = {
                "api_key": self._settings.tavily_api_key,
                "query": query,
                "search_depth": depth,
                "max_results": max_results,
                "include_answer": False,
                "include_raw_content": False,
                "include_usage": True,
            }
            t0 = time.perf_counter()
            try:
                resp = self._session().post(url, json=payload, timeout=7.0)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    sp.set_status("error")
                    sp.set_attributes(cache_hit=False, http_status=resp.status_code, ok=False, result_count=0)
                    sp.set_outputs(cache_hit=False, http_status=resp.status_code, ok=False, result_count=0, results=[])
                    return [], CallTelemetry(
                        provider="tavily",
                        model=f"tavily-{depth}",
                        role="web_search",
                        wall_ms=round(wall_ms, 1),
                        total_attempt_wall_ms=round(wall_ms, 1),
                        ok=False,
                        error=f"HTTP {resp.status_code}",
                        span_id=sp.span_id,
                    )
                body = resp.json()
                credits_used = float((body.get("usage") or {}).get("credits") or 1.0)
                equiv_usd = round(credits_used * TAVILY_EQUIV_USD, 7)
                results = [
                    {
                        "title": str(item.get("title", ""))[:90],
                        "url": str(item.get("url", ""))[:180],
                        "content": _clean_search_snippet(str(item.get("content", "")), max_chars=550),
                    }
                    for item in (body.get("results") or [])[:max_results]
                ]
                with self._cache_lock:
                    expired = [k for k, (_, exp) in self._search_cache.items() if exp <= now]
                    for k in expired:
                        del self._search_cache[k]
                    self._search_cache[cache_key] = (results, now + 90.0)
                sp.set_attributes(cache_hit=False, http_status=200, ok=True, result_count=len(results), credits_used=credits_used, equiv_usd=equiv_usd)
                sp.set_outputs(cache_hit=False, http_status=200, ok=True, result_count=len(results), results=results, equiv_usd=equiv_usd)
                return results, CallTelemetry(
                    provider="tavily",
                    model=f"tavily-{depth}",
                    role="web_search",
                    wall_ms=round(wall_ms, 1),
                    total_attempt_wall_ms=round(wall_ms, 1),
                    equiv_usd=equiv_usd,
                    ok=True,
                    span_id=sp.span_id,
                )
            except Exception as exc:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                err = str(exc)[:120]
                sp.set_error(err)
                sp.set_attributes(cache_hit=False, ok=False, result_count=0)
                sp.set_outputs(cache_hit=False, ok=False, error=err, result_count=0, results=[])
                return [], CallTelemetry(
                    provider="tavily",
                    model=f"tavily-{depth}",
                    role="web_search",
                    wall_ms=round(wall_ms, 1),
                    total_attempt_wall_ms=round(wall_ms, 1),
                    ok=False,
                    error=err,
                    span_id=sp.span_id,
                )

    def call_web_search(
        self,
        query: str,
        *,
        max_results: int = 2,
        use_cache: bool = True,
    ) -> tuple[list[dict[str, str]], CallTelemetry]:
        """Firecrawl instant primary (highlights=true, 18 rpm limiter) -> instant 0-sleep Tavily fast failover."""
        pref = self._settings.web_search_provider
        if pref in ("auto", "firecrawl") and self.firecrawl_configured():
            res, tel = self.call_firecrawl_search(query, max_results=max_results, use_cache=use_cache)
            if tel.ok and res:
                return res, tel
            if self.tavily_configured():
                log_event(
                    "provider.search",
                    "firecrawl_failover_to_tavily",
                    level=logging.WARNING,
                    error=tel.error[:120],
                    retries_429=tel.retries_429,
                )
                return self.call_tavily(query, depth="fast", max_results=max_results, use_cache=use_cache)
            return res, tel
        return self.call_tavily(query, depth="fast", max_results=max_results, use_cache=use_cache)

    def call_openrouter_chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        role: str = "verifier",
        max_tokens: int = 160,
        timeout: float = 10.0,
    ) -> tuple[str, CallTelemetry]:
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._settings.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://127.0.0.1:5173",
            "X-Title": "KAIRO Control Room",
        }
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "reasoning": {"effort": "none"},
        }
        with trace_span(
            "provider.openrouter",
            f"chat.{role}",
            attributes={"model": model, "role": role, "max_tokens": max_tokens, "temperature": 0.0, "reasoning_effort": "none"},
            inputs={
                "provider": "openrouter",
                "model": model,
                "role": role,
                "messages": _sanitize_messages_for_trace(messages),
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "reasoning_effort": "none",
                "stream": False,
            },
        ) as sp:
            t0 = time.perf_counter()
            try:
                resp = self._session().post(url, headers=headers, json=payload, timeout=timeout)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    err = f"HTTP {resp.status_code}: {resp.text[:120]}"
                    sp.set_status("error")
                    sp.set_attributes(http_status=resp.status_code, ok=False, error=err)
                    sp.set_outputs(ok=False, http_status=resp.status_code, error=err)
                    return "", CallTelemetry(
                        provider="openrouter",
                        model=model,
                        role=role,
                        wall_ms=round(wall_ms, 1),
                        total_attempt_wall_ms=round(wall_ms, 1),
                        ok=False,
                        error=err,
                        span_id=sp.span_id,
                        temperature=0.0,
                        max_tokens=max_tokens,
                        reasoning_effort="none",
                    )
                data = resp.json()
                ch = data["choices"][0]
                txt = (ch["message"].get("content") or "").strip()
                finish = ch.get("finish_reason") or "stop"
                u = data.get("usage") or {}
                pt = int(u.get("prompt_tokens") or 0)
                ct = int(u.get("completion_tokens") or 0)
                rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                pin, pout = PROD_PRICE_PER_M.get(model, (0.02, 0.10))
                prompt_usd = (pt * pin) / 1_000_000.0
                comp_usd = (ct * pout) / 1_000_000.0
                usd = prompt_usd + comp_usd
                self.ledger.update(f"{model}:none", wall_ms, 100.0, ct, wall_ms)
                sp.set_attributes(
                    http_status=200,
                    ok=True,
                    finish_reason=finish,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    reasoning_tokens=rt,
                    equiv_usd=round(usd, 7),
                )
                sp.set_outputs(
                    content=_sanitize_text_for_trace(txt),
                    finish_reason=finish,
                    http_status=200,
                    ok=True,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    reasoning_tokens=rt,
                    prompt_cost=round(prompt_usd, 7),
                    completion_cost=round(comp_usd, 7),
                    equiv_usd=round(usd, 7),
                )
                return txt, CallTelemetry(
                    provider="openrouter",
                    model=model,
                    role=role,
                    wall_ms=round(wall_ms, 1),
                    total_attempt_wall_ms=round(wall_ms, 1),
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    reasoning_tokens=rt,
                    equiv_usd=round(usd, 7),
                    ok=True,
                    finish_reason=finish,
                    span_id=sp.span_id,
                    temperature=0.0,
                    max_tokens=max_tokens,
                    reasoning_effort="none",
                )
            except Exception as exc:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                err = str(exc)[:120]
                sp.set_error(err)
                sp.set_attributes(ok=False)
                sp.set_outputs(ok=False, error=err)
                return "", CallTelemetry(
                    provider="openrouter",
                    model=model,
                    role=role,
                    wall_ms=round(wall_ms, 1),
                    total_attempt_wall_ms=round(wall_ms, 1),
                    ok=False,
                    error=err,
                    span_id=sp.span_id,
                    temperature=0.0,
                    max_tokens=max_tokens,
                    reasoning_effort="none",
                )
