"""Live provider clients with persistent HTTP keep-alive, EWMA ledger, and Groq WAF hygiene."""
from __future__ import annotations

import base64
import json
import logging
import math
import threading
import time
from typing import Any

import requests

from app.config import Settings, get_settings
from app.contracts import (
    CallTelemetry,
    ControlPlaneSignals,
    InputMode,
    STTTelemetry,
    ToolName,
)
from app.telemetry.logging import log_event
from app.telemetry.tracing import trace_span

PROD_PRICE_PER_M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.10, 0.30),
    "openai/gpt-oss-120b": (0.15, 0.75),
    "qwen/qwen3.8-27b": (0.10, 0.30),
    "meta-llama/llama-prompt-guard-2-22m": (0.02, 0.02),
    "deepseek/deepseek-v4.1-flash-1017": (0.02, 0.10),
    "deepseek/deepseek-v4-flash-vision-exp": (0.05, 0.20),
    "openai/gpt-4.1": (2.00, 8.00),
    "deepseek/deepseek-chat-v3-0324": (0.30, 0.88),
}
CLEF_EQUIV_USD = 0.00005
TAVILY_EQUIV_USD = 0.004

_GROQ_BANNED_TOP_KEYS = {"logprobs", "top_logprobs", "logit_bias"}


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


class EWMALatencyLedger:
    """Thread-safe EWMA tracker for per-model latency, queue pressure, and throughput."""

    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = alpha
        self._lock = threading.Lock()
        self._stats: dict[str, dict[str, float]] = {
            "qwen/qwen3.8-27b:none": {"ms": 250.0, "queue_ms": 50.0, "tps": 480.0},
            "openai/gpt-oss-20b:low": {"ms": 460.0, "queue_ms": 180.0, "tps": 800.0},
            "openai/gpt-oss-120b:low": {"ms": 673.0, "queue_ms": 220.0, "tps": 460.0},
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


class ProviderHub:
    """Persistent HTTP keep-alive client hub for Groq, Cloudflare Clef-Omni, OpenRouter, and Tavily."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._tls = threading.local()
        self.ledger = EWMALatencyLedger()
        self._cache_lock = threading.Lock()
        self._tavily_cache: dict[str, tuple[list[dict[str, str]], float]] = {}

    def _session(self) -> requests.Session:
        s = getattr(self._tls, "session", None)
        if s is None:
            s = requests.Session()
            s.headers.update({"User-Agent": "KAIRO-Engine/4.0"})
            adapter = requests.adapters.HTTPAdapter(pool_connections=12, pool_maxsize=12)
            s.mount("https://", adapter)
            self._tls.session = s
        return s

    def provider_status(self) -> dict[str, bool]:
        return {
            "groq": bool(self._settings.groq_api_key and "your_" not in self._settings.groq_api_key),
            "cloudflare": bool(
                self._settings.cloudflare_account_id
                and self._settings.cloudflare_api_token
                and "your_" not in self._settings.cloudflare_api_token
            ),
            "openrouter": bool(self._settings.openrouter_api_key and "your_" not in self._settings.openrouter_api_key),
            "tavily": bool(self._settings.tavily_api_key and "your_" not in self._settings.tavily_api_key),
        }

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

        with trace_span(
            "provider.groq",
            f"chat.{role}",
            attributes={
                "model": model,
                "role": role,
                "reasoning_effort": reasoning_effort or "none",
                "max_completion_tokens": max_completion_tokens,
            },
        ) as sp:
            retries_429 = 0
            for attempt in range(4):
                t0 = time.perf_counter()
                try:
                    resp = self._session().post(url, headers=headers, json=payload, timeout=timeout)
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status_code == 429 and attempt < 3:
                        retries_429 += 1
                        retry_after = float(resp.headers.get("retry-after", 1.5 * (attempt + 1)))
                        log_event(
                            "provider.groq",
                            "rate_limited_429",
                            level=logging.WARNING,
                            model=model,
                            role=role,
                            attempt=attempt + 1,
                            retry_after_s=round(min(retry_after, 6.0), 2),
                        )
                        time.sleep(min(retry_after, 6.0))
                        continue
                    if resp.status_code != 200:
                        err = f"HTTP {resp.status_code}: {resp.text[:160]}"
                        sp.set_status("error")
                        sp.set_attributes(http_status=resp.status_code, ok=False, retries_429=retries_429, error=err)
                        return "", CallTelemetry(
                            provider="groq",
                            model=model,
                            role=role,
                            wall_ms=round(wall_ms, 1),
                            ok=False,
                            error=err,
                            retries_429=retries_429,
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
                    pin, pout = PROD_PRICE_PER_M.get(model, (0.15, 0.50))
                    usd = (pt * pin + ct * pout) / 1_000_000.0
                    self.ledger.update(f"{model}:{reasoning_effort or 'none'}", wall_ms, q_ms, ct, c_ms)
                    sp.set_attributes(
                        http_status=200,
                        ok=True,
                        finish_reason=finish,
                        prompt_tokens=pt,
                        completion_tokens=ct,
                        reasoning_tokens=rt,
                        queue_ms=round(q_ms, 1),
                        completion_ms=round(c_ms, 1),
                        retries_429=retries_429,
                        equiv_usd=round(usd, 7),
                    )
                    return content, CallTelemetry(
                        provider="groq",
                        model=model,
                        role=role,
                        wall_ms=round(wall_ms, 1),
                        queue_ms=round(q_ms, 1),
                        completion_ms=round(c_ms, 1),
                        prompt_tokens=pt,
                        completion_tokens=ct,
                        reasoning_tokens=rt,
                        equiv_usd=round(usd, 7),
                        ok=True,
                        finish_reason=finish,
                        retries_429=retries_429,
                    )
                except Exception as exc:
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    if attempt < 3:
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
                    sp.set_attributes(ok=False, retries_429=retries_429)
                    return "", CallTelemetry(
                        provider="groq",
                        model=model,
                        role=role,
                        wall_ms=round(wall_ms, 1),
                        ok=False,
                        error=err,
                        retries_429=retries_429,
                    )
            sp.set_error("exhausted_retries")
            sp.set_attributes(ok=False, retries_429=retries_429)
            return "", CallTelemetry(provider="groq", model=model, role=role, wall_ms=0.0, ok=False, error="exhausted_retries")

    def call_prompt_guard(self, text: str, timeout: float = 5.0) -> tuple[float, CallTelemetry]:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self._settings.groq_api_key}", "Content-Type": "application/json"}
        payload = sanitize_groq_payload(
            {
                "model": "meta-llama/llama-prompt-guard-2-22m",
                "messages": [{"role": "user", "content": text[:1500]}],
            }
        )
        with trace_span("provider.groq", "prompt_guard_remote", attributes={"model": "meta-llama/llama-prompt-guard-2-22m", "text_len": len(text or "")}) as sp:
            t0 = time.perf_counter()
            try:
                resp = self._session().post(url, headers=headers, json=payload, timeout=timeout)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    sp.set_status("error")
                    sp.set_attributes(http_status=resp.status_code, ok=False)
                    return 0.0, CallTelemetry(
                        provider="groq",
                        model="meta-llama/llama-prompt-guard-2-22m",
                        role="security_guard",
                        wall_ms=round(wall_ms, 1),
                        ok=False,
                        error=f"HTTP {resp.status_code}",
                    )
                data = resp.json()
                prob = float((data["choices"][0]["message"].get("content") or "0.0").strip())
                pt = int((data.get("usage") or {}).get("prompt_tokens") or 0)
                usd = round(pt * 0.02 / 1_000_000.0, 7)
                sp.set_attributes(http_status=200, ok=True, prompt_tokens=pt, malicious_prob=round(prob, 4), equiv_usd=usd)
                return prob, CallTelemetry(
                    provider="groq",
                    model="meta-llama/llama-prompt-guard-2-22m",
                    role="security_guard",
                    wall_ms=round(wall_ms, 1),
                    prompt_tokens=pt,
                    completion_tokens=1,
                    equiv_usd=usd,
                    ok=True,
                )
            except Exception as exc:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                err = str(exc)[:120]
                sp.set_error(err)
                sp.set_attributes(ok=False)
                return 0.0, CallTelemetry(
                    provider="groq",
                    model="meta-llama/llama-prompt-guard-2-22m",
                    role="security_guard",
                    wall_ms=round(wall_ms, 1),
                    ok=False,
                    error=err,
                )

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
        if not self._settings.groq_api_key or "your_" in self._settings.groq_api_key:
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

    def call_cloudflare_stt(
        self,
        audio_bytes: bytes,
        *,
        language: str | None = "en",
        prompt: str | None = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        """Cross-provider free fallback using Cloudflare Workers AI @cf/openai/whisper-large-v3-turbo."""
        acct = self._settings.cloudflare_account_id
        token = self._settings.cloudflare_api_token
        if not acct or not token or "your_" in token:
            raise RuntimeError("Cloudflare Workers AI credentials not configured")
        url = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/@cf/openai/whisper-large-v3-turbo"
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "audio": base64.b64encode(audio_bytes).decode("ascii"),
            "task": "transcribe",
            "vad_filter": True,
        }
        if language:
            payload["language"] = language
        if prompt:
            payload["initial_prompt"] = prompt[:800]

        with trace_span(
            "provider.cloudflare",
            "stt.whisper_turbo",
            attributes={"bytes": len(audio_bytes), "language": language or "auto"},
        ) as sp:
            resp = self._session().post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code != 200:
                err = f"Cloudflare STT HTTP {resp.status_code}: {resp.text[:200]}"
                sp.set_error(err)
                sp.set_attributes(http_status=resp.status_code, ok=False)
                raise RuntimeError(err)
            sp.set_attributes(http_status=200, ok=True)
            body = resp.json()
            result = body.get("result") if isinstance(body, dict) else None
            if isinstance(result, dict):
                return result
            return {"text": str(body.get("text") or "") if isinstance(body, dict) else ""}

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
        """Run adaptive 3-tier STT (WAV DSP -> Groq Turbo -> Groq Large v3 -> Cloudflare Whisper)."""
        from app.audio.stt import AdaptiveSTTEngine

        return AdaptiveSTTEngine(self).transcribe(
            audio_bytes,
            filename=filename,
            content_type=content_type,
            language=language,
            kb_titles=kb_titles,
            hint=hint,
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

        state_obj: dict[str, Any] = {
            "user_query": query,
            "input_mode": input_mode.value,
            "has_captured_frame": has_captured_frame,
        }
        if stt is not None:
            state_obj["stt_confidence_hint"] = (
                "low" if stt.avg_logprob < -0.55 else ("medium" if stt.avg_logprob < -0.35 else "high")
            )

        questions: dict[str, Any] = {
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

        with trace_span(
            "provider.clef",
            "decision_route",
            attributes={
                "model": "@cf/cloudflare/clef-omni",
                "input_mode": input_mode.value,
                "has_captured_frame": has_captured_frame,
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
                    fb = self._fallback_signals(query)
                    sp.set_status("fallback")
                    sp.set_attributes(
                        http_status=resp.status_code,
                        ok=False,
                        fallback_used=True,
                        error=f"HTTP {resp.status_code}",
                    )
                    return fb, CallTelemetry(
                        provider="cloudflare",
                        model="@cf/cloudflare/clef-omni",
                        role="router",
                        wall_ms=round(wall_ms, 1),
                        ok=False,
                        error=f"HTTP {resp.status_code}",
                    )
                ans = (resp.json().get("result") or {}).get("answers") or {}
                comp = ans.get("complexity") or {}
                probs = comp.get("probabilities") or {"low": 0.33, "medium": 0.34, "high": 0.33}
                ent = -sum(p * math.log(max(p, 1e-9)) for p in probs.values()) / math.log(3.0)
                exp_k = 0.0 * probs.get("low", 0.0) + 0.5 * probs.get("medium", 0.0) + 1.0 * probs.get("high", 0.0)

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

                signals = ControlPlaneSignals(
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
                sp.set_attributes(
                    http_status=200,
                    ok=True,
                    fallback_used=False,
                    high_risk=round(signals.high_risk, 4),
                    irreducible_ambiguity=round(signals.irreducible_ambiguity, 4),
                    needs_calc=round(signals.needs_calc, 4),
                    needs_web=round(signals.needs_web, 4),
                    needs_kb=round(signals.needs_kb, 4),
                    trap_risk=round(signals.trap_risk, 4),
                    complexity_score=signals.complexity_score,
                    router_entropy=signals.router_entropy,
                    complexity_choice=signals.complexity_choice,
                    is_incoherent=round(signals.is_incoherent, 4),
                    needs_camera=round(signals.needs_camera, 4),
                    vision_route=signals.vision_route,
                    selected_tools=[t.value for t in selected_tools],
                    equiv_usd=CLEF_EQUIV_USD,
                )
                return signals, CallTelemetry(
                    provider="cloudflare",
                    model="@cf/cloudflare/clef-omni",
                    role="router",
                    wall_ms=round(wall_ms, 1),
                    equiv_usd=CLEF_EQUIV_USD,
                    ok=True,
                )
            except Exception as exc:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                err = str(exc)[:120]
                sp.set_status("fallback")
                sp.set_attributes(ok=False, fallback_used=True, error=err)
                return self._fallback_signals(query), CallTelemetry(
                    provider="cloudflare",
                    model="@cf/cloudflare/clef-omni",
                    role="router",
                    wall_ms=round(wall_ms, 1),
                    ok=False,
                    error=err,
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

    def call_tavily(
        self,
        query: str,
        *,
        depth: str = "fast",
        max_results: int = 2,
        use_cache: bool = True,
    ) -> tuple[list[dict[str, str]], CallTelemetry]:
        cache_key = f"{depth}:{query.strip().lower()}"
        now = time.monotonic()
        with trace_span("provider.tavily", "web_search", attributes={"depth": depth, "max_results": max_results}) as sp:
            if use_cache:
                with self._cache_lock:
                    entry = self._tavily_cache.get(cache_key)
                    if entry is not None and entry[1] > now:
                        sp.set_attributes(cache_hit=True, result_count=len(entry[0]), ok=True, equiv_usd=0.0)
                        return entry[0], CallTelemetry(
                            provider="tavily",
                            model=f"tavily-{depth}-cache",
                            role="web_search",
                            wall_ms=0.5,
                            equiv_usd=0.0,
                            ok=True,
                        )

            url = "https://api.tavily.com/search"
            payload = {
                "api_key": self._settings.tavily_api_key,
                "query": query,
                "search_depth": depth,
                "max_results": max_results,
                "include_answer": False,
                "include_raw_content": False,
            }
            t0 = time.perf_counter()
            try:
                resp = self._session().post(url, json=payload, timeout=7.0)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    sp.set_status("error")
                    sp.set_attributes(cache_hit=False, http_status=resp.status_code, ok=False, result_count=0)
                    return [], CallTelemetry(
                        provider="tavily",
                        model=f"tavily-{depth}",
                        role="web_search",
                        wall_ms=round(wall_ms, 1),
                        ok=False,
                        error=f"HTTP {resp.status_code}",
                    )
                results = [
                    {
                        "title": str(item.get("title", ""))[:80],
                        "url": str(item.get("url", ""))[:180],
                        "content": str(item.get("content", ""))[:260],
                    }
                    for item in (resp.json().get("results") or [])[:max_results]
                ]
                with self._cache_lock:
                    expired = [k for k, (_, exp) in self._tavily_cache.items() if exp <= now]
                    for k in expired:
                        del self._tavily_cache[k]
                    self._tavily_cache[cache_key] = (results, now + 90.0)
                sp.set_attributes(cache_hit=False, http_status=200, ok=True, result_count=len(results), equiv_usd=TAVILY_EQUIV_USD)
                return results, CallTelemetry(
                    provider="tavily",
                    model=f"tavily-{depth}",
                    role="web_search",
                    wall_ms=round(wall_ms, 1),
                    equiv_usd=TAVILY_EQUIV_USD,
                    ok=True,
                )
            except Exception as exc:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                err = str(exc)[:120]
                sp.set_error(err)
                sp.set_attributes(cache_hit=False, ok=False, result_count=0)
                return [], CallTelemetry(
                    provider="tavily",
                    model=f"tavily-{depth}",
                    role="web_search",
                    wall_ms=round(wall_ms, 1),
                    ok=False,
                    error=err,
                )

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
            attributes={"model": model, "role": role, "max_tokens": max_tokens},
        ) as sp:
            t0 = time.perf_counter()
            try:
                resp = self._session().post(url, headers=headers, json=payload, timeout=timeout)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    err = f"HTTP {resp.status_code}: {resp.text[:120]}"
                    sp.set_status("error")
                    sp.set_attributes(http_status=resp.status_code, ok=False, error=err)
                    return "", CallTelemetry(
                        provider="openrouter",
                        model=model,
                        role=role,
                        wall_ms=round(wall_ms, 1),
                        ok=False,
                        error=err,
                    )
                data = resp.json()
                txt = (data["choices"][0]["message"].get("content") or "").strip()
                u = data.get("usage") or {}
                pt, ct = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
                pin, pout = PROD_PRICE_PER_M.get(model, (0.02, 0.10))
                usd = (pt * pin + ct * pout) / 1_000_000.0
                self.ledger.update(f"{model}:none", wall_ms, 100.0, ct, wall_ms)
                sp.set_attributes(
                    http_status=200,
                    ok=True,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    equiv_usd=round(usd, 7),
                )
                return txt, CallTelemetry(
                    provider="openrouter",
                    model=model,
                    role=role,
                    wall_ms=round(wall_ms, 1),
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    equiv_usd=round(usd, 7),
                    ok=True,
                )
            except Exception as exc:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                err = str(exc)[:120]
                sp.set_error(err)
                sp.set_attributes(ok=False)
                return "", CallTelemetry(
                    provider="openrouter",
                    model=model,
                    role=role,
                    wall_ms=round(wall_ms, 1),
                    ok=False,
                    error=err,
                )
