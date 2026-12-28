"""Opt-in, secret-safe LangSmith REST batch exporter with full hierarchy, timing, and properties.

Design guarantees:
1. Completely opt-in: disabled with zero threads and zero network overhead unless
   LANGSMITH_TRACING=true and a non-placeholder LANGSMITH_API_KEY is configured.
2. Zero extra runtime dependencies: uses stdlib + `requests` directly against
   POST {endpoint}/api/v1/runs/batch (zero bloat inside the VM / container).
3. True 1:1 hierarchy & zero duplicates: merges every CallTelemetry directly into its
   exact TraceSpan (via CallTelemetry.span_id, with smart fallback for legacy traces)
   so LLM/router/tool runs sit at their true stage parent with real microsecond timing.
4. Full LangSmith UI fidelity: microsecond UTC timestamps, `events` lifecycle array
   (`start`, custom retry/hedge events, `error`, `end`), native LangChain message /
   generation envelopes on `llm` runs, `documents` on `retriever` runs, `invocation_params`,
   `runtime`, `thread_id`, `usage_metadata` with reasoning token details & exact costs,
   and clean `inputs` vs `outputs` separation on every span.
5. Secret- & privacy-safe: recursively scrubs secrets (including `lsv2_`, `gsk_`, `sk-`,
   `hf_`, `tvly-`, AWS SigV4, base64 data URIs), and hashes content when
   KAIRO_LANGSMITH_SCRUB_CONTENT=true or KAIRO_LOG_REDACT_CONTENT=true.
"""
from __future__ import annotations

import logging
import platform
import queue
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol

import requests

from app.config import Settings
from app.contracts import CallTelemetry, TelemetryTrace, TraceSpan
from app.providers.hub import PROD_PRICE_PER_M
from app.telemetry.logging import _scrub_string, log_event, preview_text, redact_dict

_KAIRO_LS_NAMESPACE = uuid.UUID("8f5c7a1e-4b3d-4c2a-9e6f-1d2c3b4a5e6f")
_BATCH_CHUNK_SIZE = 50
_VALID_RUN_TYPES = frozenset({"chain", "llm", "tool", "retriever", "embedding", "prompt", "parser"})

_RUNTIME_INFO: dict[str, Any] = {
    "runtime": "python",
    "runtime_version": platform.python_version(),
    "py_implementation": platform.python_implementation(),
    "platform": platform.platform(),
    "sdk": "kairo-langsmith-rest",
    "sdk_version": "4.0.0",
    "library": "kairo",
    "library_version": "4.0.0",
    "python_executable_hint": sys.implementation.name,
}

# Known keys for splitting flat legacy TraceSpan.attributes (for pre-fix stored traces).
_LEGACY_INPUT_KEYS = frozenset(
    {
        "query",
        "input_mode",
        "policy_mode",
        "source",
        "text_len",
        "snippet_count",
        "depth",
        "max_results",
        "top_k",
        "include_kb",
        "model",
        "role",
        "model_dir",
        "profile",
        "max_edge",
        "quality",
        "has_captured_frame",
        "question_count",
        "max_completion_tokens",
        "max_tokens",
        "reasoning_effort",
        "temperature",
        "sla_rem_ms",
        "can_escalate",
        "bytes",
        "language",
        "input_bytes",
        "requested_language",
        "has_hint",
        "doc_id",
        "title",
    }
)

_CONTENT_KEYS = frozenset(
    {
        "query",
        "text",
        "answer",
        "answer_preview",
        "content",
        "prompt",
        "preview",
        "text_preview",
        "ans_a_preview",
        "user_query",
        "snippet",
        "page_content",
        "raw",
        "core_answer",
    }
)

_ROLE_TO_LC_CLASS: dict[str, str] = {
    "system": "SystemMessage",
    "user": "HumanMessage",
    "human": "HumanMessage",
    "assistant": "AIMessage",
    "ai": "AIMessage",
    "tool": "ToolMessage",
}


class LangSmithTransportProtocol(Protocol):
    def post_batch(self, runs: list[dict[str, Any]]) -> dict[str, Any]: ...


def _deterministic_uuid(*parts: str) -> str:
    return str(uuid.uuid5(_KAIRO_LS_NAMESPACE, "|".join(parts)))


def _parse_utc_iso(value: str | None, *, fallback: datetime | None = None) -> datetime:
    if value:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is None:
                return dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError:
            pass
    return fallback if fallback is not None else datetime.now(timezone.utc)


def _iso_us_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _dotted_segment(dt: datetime, run_id: str) -> str:
    return f"{dt.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}{run_id}"


def _scrub_content_recursive(value: Any, *, key: str = "", depth: int = 0) -> Any:
    if depth > 8:
        return value
    if isinstance(value, str):
        if key in _CONTENT_KEYS:
            return preview_text(value, max_chars=4000, redact_content=True)
        return _scrub_string(value)
    if isinstance(value, dict):
        return {str(k): _scrub_content_recursive(v, key=str(k).lower(), depth=depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_content_recursive(item, key=key, depth=depth + 1) for item in value]
    return value


def _sanitize_payload(data: dict[str, Any], *, scrub_content: bool) -> dict[str, Any]:
    safe = redact_dict(data)
    if scrub_content:
        return _scrub_content_recursive(safe)
    return safe


def _to_lc_messages(raw_messages: list[dict[str, Any]], *, scrub_content: bool) -> list[list[dict[str, Any]]]:
    lc_msgs: list[dict[str, Any]] = []
    for msg in raw_messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").lower()
        cls_name = _ROLE_TO_LC_CLASS.get(role, "HumanMessage")
        content = msg.get("content")
        if isinstance(content, str):
            safe_content: Any = preview_text(content, redact_content=True) if scrub_content else _scrub_string(content)
        elif isinstance(content, list):
            parts: list[Any] = []
            for p in content:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "text":
                    txt = str(p.get("text") or "")
                    parts.append(
                        {
                            "type": "text",
                            "text": preview_text(txt, redact_content=True) if scrub_content else _scrub_string(txt),
                        }
                    )
                else:
                    parts.append(redact_dict(p))
            safe_content = parts
        else:
            safe_content = _scrub_string(str(content or ""))
        lc_msgs.append({"id": ["langchain_core", "messages", cls_name], "kwargs": {"content": safe_content}})
    return [lc_msgs]


def _compute_cost_parts(call: CallTelemetry) -> tuple[float, float, float]:
    pin, pout = PROD_PRICE_PER_M.get(call.model, (0.0, 0.0))
    if call.provider in ("groq", "openrouter") and (pin > 0 or pout > 0) and (call.prompt_tokens > 0 or call.completion_tokens > 0):
        p_cost = round((int(call.prompt_tokens) * pin) / 1_000_000.0, 7)
        c_cost = round((int(call.completion_tokens) * pout) / 1_000_000.0, 7)
        return p_cost, c_cost, round(p_cost + c_cost, 7)
    return 0.0, 0.0, round(float(call.equiv_usd or 0.0), 7)


def _build_usage_metadata(call: CallTelemetry) -> dict[str, Any]:
    pt = int(call.prompt_tokens)
    ct = int(call.completion_tokens)
    rt = int(call.reasoning_tokens)
    total = pt + ct
    p_cost, c_cost, t_cost = _compute_cost_parts(call)
    usage: dict[str, Any] = {
        "input_tokens": pt,
        "output_tokens": ct,
        "total_tokens": total,
        "input_token_details": {},
        "output_token_details": {"reasoning": rt} if rt > 0 else {},
    }
    if t_cost > 0:
        usage["total_cost"] = t_cost
    if p_cost > 0:
        usage["input_cost"] = p_cost
    if c_cost > 0:
        usage["output_cost"] = c_cost
    return usage


def _map_span_run_type(component: str, operation: str, matched_call: CallTelemetry | None = None) -> str:
    comp = component.strip().lower()
    op = operation.strip().lower()
    if comp in ("provider.groq", "provider.sarvam", "provider.openrouter") and op.startswith("chat."):
        return "llm"
    if matched_call is not None and matched_call.provider in ("groq", "sarvam", "openrouter") and matched_call.role != "security_guard":
        return "llm"
    if comp in ("provider.tavily", "provider.firecrawl") or op == "web_search":
        return "tool"
    if comp in ("provider.clef", "provider.nace_drex", "provider.sarvam", "provider.groq", "provider.cloudflare") and (op == "decision_route" or "prompt_guard" in op):
        return "chain"
    if comp in ("rag", "kb", "retrieval", "retriever") or "retrieve" in op or "kb_search" in op:
        return "retriever"
    if comp in ("embed", "embedding", "routing.gates") or "embed" in op:
        return "embedding"
    if comp in ("tool", "tools", "media", "provider.deepgram") or op.startswith("calc") or op.startswith("stt."):
        return "tool"
    if comp in ("parser", "reconciler", "reconcile"):
        return "parser"
    return "chain"


def _call_run_type(call: CallTelemetry) -> str:
    if call.provider in ("groq", "sarvam", "openrouter") and call.role != "security_guard":
        return "llm"
    if call.provider in ("tavily", "firecrawl", "deepgram") or call.role == "web_search":
        return "tool"
    return "chain"


def _build_events(
    start_dt: datetime,
    end_dt: datetime,
    custom_events: list[dict[str, Any]] | None = None,
    *,
    error: str | None = None,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = [{"name": "start", "time": _iso_us_z(start_dt)}]
    if custom_events:
        for ev in custom_events:
            if not isinstance(ev, dict) or not ev.get("name"):
                continue
            ev_time = ev.get("time") or _iso_us_z(start_dt)
            entry: dict[str, Any] = {"name": str(ev["name"]), "time": str(ev_time)}
            if ev.get("kwargs"):
                entry["kwargs"] = redact_dict(ev["kwargs"])
            events.append(entry)
    if error:
        events.append({"name": "error", "time": _iso_us_z(end_dt), "kwargs": {"error": _scrub_string(error)[:300]}})
    events.append({"name": "end", "time": _iso_us_z(end_dt)})
    return events


def _split_legacy_attributes(attrs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    ins: dict[str, Any] = {}
    outs: dict[str, Any] = {}
    for k, v in attrs.items():
        if k.lower() in _LEGACY_INPUT_KEYS:
            ins[k] = v
        else:
            outs[k] = v
    return ins, outs


def _match_calls_to_spans(
    calls: list[CallTelemetry],
    ordered_spans: list[TraceSpan],
) -> tuple[dict[str, CallTelemetry], list[CallTelemetry]]:
    """Pair every CallTelemetry 1:1 with its true TraceSpan (zero duplicates, zero detached runs)."""
    by_span_id: dict[str, CallTelemetry] = {}
    valid_span_ids = {sp.span_id for sp in ordered_spans}
    used_call_indices: set[int] = set()

    # Pass 1: exact span_id link recorded by ProviderHub
    for idx, call in enumerate(calls):
        if call.span_id and call.span_id in valid_span_ids and call.span_id not in by_span_id:
            by_span_id[call.span_id] = call
            used_call_indices.add(idx)

    # Pass 2: legacy fallback matching for traces persisted before CallTelemetry.span_id existed
    for idx, call in enumerate(calls):
        if idx in used_call_indices:
            continue
        prov = (call.provider or "").lower()
        role = (call.role or "").lower()
        matched_sp: TraceSpan | None = None
        for sp in ordered_spans:
            if sp.span_id in by_span_id:
                continue
            comp = sp.component.lower()
            op = sp.operation.lower()
            if prov in ("cloudflare", "nace_drex", "sarvam") and role == "router" and op == "decision_route":
                matched_sp = sp
                break
            if prov in ("tavily", "firecrawl") and comp == f"provider.{prov}" and op == "web_search":
                matched_sp = sp
                break
            if prov == "groq" and role == "security_guard" and comp == "provider.groq" and "prompt_guard" in op:
                matched_sp = sp
                break
            if prov in ("groq", "sarvam", "openrouter") and comp == f"provider.{prov}" and op == f"chat.{role}":
                sp_model = str((sp.attributes or {}).get("model") or "")
                if not sp_model or sp_model == call.model:
                    matched_sp = sp
                    break
        if matched_sp is not None:
            by_span_id[matched_sp.span_id] = call
            used_call_indices.add(idx)

    unmatched = [call for idx, call in enumerate(calls) if idx not in used_call_indices]
    return by_span_id, unmatched


def _compute_span_times(
    sp: TraceSpan,
    root_dt: datetime,
    parent_dt: datetime,
) -> tuple[datetime, datetime]:
    has_us_start = bool(sp.started_at and len(sp.started_at) >= 26 and "." in sp.started_at)
    if has_us_start:
        raw_start = _parse_utc_iso(sp.started_at, fallback=root_dt + timedelta(milliseconds=max(0.0, float(sp.start_offset_ms))))
    else:
        raw_start = root_dt + timedelta(milliseconds=max(0.0, float(sp.start_offset_ms)))
    start_dt = max(parent_dt + timedelta(microseconds=1), raw_start)

    if sp.ended_at:
        raw_end = _parse_utc_iso(sp.ended_at, fallback=start_dt + timedelta(milliseconds=max(0.0, float(sp.duration_ms))))
        end_dt = max(start_dt + timedelta(microseconds=max(1, int(float(sp.duration_ms) * 1000))), raw_end)
    else:
        dur_us = max(0, int(round(max(0.0, float(sp.duration_ms)) * 1000.0)))
        end_dt = start_dt + timedelta(microseconds=dur_us)
    return start_dt, end_dt


def _build_llm_run_fields(
    *,
    name: str,
    span_inputs: dict[str, Any],
    span_outputs: dict[str, Any],
    call: CallTelemetry | None,
    scrub_content: bool,
    thread_id: str,
    trace_id: str,
    span_id: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    provider = str(span_inputs.get("provider") or (call.provider if call else "groq"))
    model = str(span_inputs.get("model") or (call.model if call else ""))
    role = str(span_inputs.get("role") or (call.role if call else "primary"))
    temp = span_inputs.get("temperature", call.temperature if call else None)
    max_tok = span_inputs.get("max_completion_tokens", span_inputs.get("max_tokens", call.max_tokens if call else None))
    effort = span_inputs.get("reasoning_effort", call.reasoning_effort if call else None)

    raw_msgs = span_inputs.get("messages")
    if isinstance(raw_msgs, list) and raw_msgs:
        inputs_obj: dict[str, Any] = {"messages": _to_lc_messages(raw_msgs, scrub_content=scrub_content)}
    else:
        inputs_obj = _sanitize_payload(
            {"provider": provider, "model": model, "role": role, **{k: v for k, v in span_inputs.items() if k != "messages"}},
            scrub_content=scrub_content,
        )

    usage = _build_usage_metadata(call) if call is not None else {
        "input_tokens": int(span_outputs.get("prompt_tokens") or 0),
        "output_tokens": int(span_outputs.get("completion_tokens") or 0),
        "total_tokens": int(span_outputs.get("prompt_tokens") or 0) + int(span_outputs.get("completion_tokens") or 0),
        "input_token_details": {},
        "output_token_details": (
            {"reasoning": int(span_outputs.get("reasoning_tokens") or 0)}
            if int(span_outputs.get("reasoning_tokens") or 0) > 0
            else {}
        ),
    }

    finish = str(span_outputs.get("finish_reason") or (call.finish_reason if call else "stop"))
    raw_content = span_outputs.get("content")
    if isinstance(raw_content, str):
        safe_text = preview_text(raw_content, max_chars=4000, redact_content=True) if scrub_content else _scrub_string(raw_content)
        outputs_obj: dict[str, Any] = {
            "generations": [
                [
                    {
                        "text": safe_text,
                        "generation_info": {"finish_reason": finish},
                        "message": {
                            "id": ["langchain_core", "messages", "AIMessage"],
                            "kwargs": {
                                "content": safe_text,
                                "usage_metadata": {
                                    "input_tokens": usage["input_tokens"],
                                    "output_tokens": usage["output_tokens"],
                                    "total_tokens": usage["total_tokens"],
                                    "output_token_details": usage["output_token_details"],
                                },
                            },
                        },
                    }
                ]
            ],
            "llm_output": {
                "model_name": model,
                "token_usage": {
                    "prompt_tokens": usage["input_tokens"],
                    "completion_tokens": usage["output_tokens"],
                    "total_tokens": usage["total_tokens"],
                },
            },
        }
    else:
        outputs_obj = _sanitize_payload(
            {
                "finish_reason": finish,
                "ok": bool(span_outputs.get("ok", call.ok if call else True)),
                "reasoning_tokens": int(usage["output_token_details"].get("reasoning", 0)),
                "usage_metadata": usage,
                **{k: v for k, v in span_outputs.items() if k != "content"},
            },
            scrub_content=scrub_content,
        )

    invocation_params: dict[str, Any] = {
        "_type": "openai-chat",
        "model": model,
        "model_name": model,
        "stream": False,
    }
    if temp is not None:
        invocation_params["temperature"] = temp
    if max_tok is not None:
        invocation_params["max_completion_tokens"] = max_tok
    if effort is not None:
        invocation_params["reasoning_effort"] = effort

    metadata: dict[str, Any] = {
        "thread_id": thread_id,
        "ls_provider": provider,
        "ls_model_name": model,
        "ls_model_type": "chat",
        "kairo_trace_id": trace_id,
        "kairo_span_id": span_id,
        "role": role,
        "usage_metadata": usage,
    }
    if temp is not None:
        metadata["ls_temperature"] = temp
    if max_tok is not None:
        metadata["ls_max_tokens"] = max_tok
    for mk in ("queue_ms", "completion_ms", "tokens_per_sec", "retries_429", "total_attempt_wall_ms", "final_attempt_wall_ms", "http_status", "equiv_usd"):
        if mk in span_outputs:
            metadata[mk] = span_outputs[mk]
    if call is not None:
        metadata.setdefault("queue_ms", round(float(call.queue_ms), 2))
        metadata.setdefault("completion_ms", round(float(call.completion_ms), 2))
        metadata.setdefault("retries_429", int(call.retries_429))
        metadata.setdefault("total_attempt_wall_ms", round(float(call.total_attempt_wall_ms or call.wall_ms), 2))
        metadata.setdefault("equiv_usd", float(call.equiv_usd))
        metadata["actual_usd"] = float(call.actual_usd)

    extra = {
        "invocation_params": invocation_params,
        "runtime": _RUNTIME_INFO,
        "metadata": redact_dict(metadata),
    }
    return inputs_obj, outputs_obj, extra


def trace_to_langsmith_runs(
    trace: TelemetryTrace,
    *,
    project_name: str,
    scrub_content: bool = False,
) -> list[dict[str, Any]]:
    """Convert a KAIRO TelemetryTrace into a clean, hierarchical, non-duplicate LangSmith batch."""
    root_dt = _parse_utc_iso(trace.created_at)
    root_end_dt = root_dt + timedelta(microseconds=max(0, int(round(max(0.0, float(trace.wall_ms)) * 1000.0))))
    root_id = _deterministic_uuid("trace", trace.trace_id)
    root_dotted = _dotted_segment(root_dt, root_id)
    thread_id = (trace.session_id or trace.request_id or trace.trace_id).strip()

    query_out = preview_text(trace.query, max_chars=4000, redact_content=True) if scrub_content else _scrub_string(trace.query)
    answer_out = preview_text(trace.answer, max_chars=4000, redact_content=True) if scrub_content else _scrub_string(trace.answer)
    citations_out = (
        [{"title": preview_text(c.get("title", ""), redact_content=True), "kind": c.get("kind", "")} for c in trace.citations]
        if scrub_content
        else [redact_dict(dict(c)) for c in trace.citations]
    )
    tool_outputs_out = _sanitize_payload(dict(trace.tool_outputs or {}), scrub_content=scrub_content)

    tags = [
        f"env:{trace.environment or 'local'}",
        f"plan:{trace.plan.value}",
        f"band:{trace.band}",
        f"mode:{trace.input_mode.value}",
        f"policy:{trace.policy_mode.value}",
    ]
    if trace.router_model:
        tags.append(f"router:{trace.router_model}")
    if trace.run_tag:
        tags.append(f"run:{trace.run_tag}")
    if trace.blocked:
        tags.append("blocked")
    if trace.escalated:
        tags.append("escalated")
    if trace.hedged:
        tags.append("hedged")
    if not trace.under_sla:
        tags.append("sla_miss")

    root_metadata = redact_dict(
        {
            "thread_id": thread_id,
            "kairo_trace_id": trace.trace_id,
            "request_id": trace.request_id,
            "session_id": trace.session_id,
            "environment": trace.environment,
            "run_tag": trace.run_tag,
            "router_model": trace.router_model,
            "plan": trace.plan.value,
            "band": trace.band,
            "stop_reason": trace.stop_reason,
            "sla_ms": trace.sla_ms,
            "wall_ms": trace.wall_ms,
            "under_sla": trace.under_sla,
            "llm_calls": trace.llm_calls,
            "total_tokens": trace.total_tokens,
            "reasoning_tokens": trace.reasoning_tokens,
            "image_profile": trace.image_profile,
            "image_raw_kb": trace.image_raw_kb,
            "image_sent_kb": trace.image_sent_kb,
            "image_kb_saved": trace.image_kb_saved,
            "confidence": trace.confidence.model_dump(),
            "cost": trace.cost.model_dump(),
            "security": trace.security.model_dump(exclude={"deterministic_reply"}),
            "gates": trace.gates.model_dump(),
            "signals": trace.signals.model_dump(mode="json"),
            "budget": trace.budget.model_dump(mode="json"),
            "media_assets": [m.model_dump() for m in trace.media_assets],
            "stt": trace.stt.model_dump() if trace.stt is not None else None,
            "dag_nodes": [n.model_dump() for n in trace.dag_nodes],
        }
    )

    root_inputs: dict[str, Any] = {
        "query": query_out,
        "input_mode": trace.input_mode.value,
        "policy_mode": trace.policy_mode.value,
        "has_captured_frame": bool(trace.media_assets),
        "media_count": len(trace.media_assets),
    }
    if trace.stt is not None:
        root_inputs["stt"] = trace.stt.model_dump()

    root_outputs: dict[str, Any] = {
        "answer": answer_out,
        "plan": trace.plan.value,
        "band": trace.band,
        "stop_reason": trace.stop_reason,
        "action_taken": trace.action_taken,
        "wall_ms": trace.wall_ms,
        "under_sla": trace.under_sla,
        "blocked": trace.blocked,
        "abstained": trace.abstained,
        "verified": trace.verified,
        "escalated": trace.escalated,
        "hedged": trace.hedged,
        "calibrated_conf": trace.confidence.calibrated,
        "cross_family_agree": trace.cross_family_agree,
        "reconcile_note": trace.reconcile_note,
        "citations": citations_out,
    }
    if tool_outputs_out:
        root_outputs["tool_outputs"] = tool_outputs_out

    ordered_spans = sorted(trace.spans, key=lambda s: (float(s.start_offset_ms), s.span_id))
    spans_by_id = {sp.span_id: sp for sp in ordered_spans}
    matched_calls_by_span, unmatched_calls = _match_calls_to_spans(trace.calls, ordered_spans)

    child_runs: list[dict[str, Any]] = []
    span_meta: dict[str, tuple[str, datetime, datetime, str]] = {}
    max_end_dt = root_end_dt

    def _resolve_span_chain(sp: TraceSpan, visiting: set[str]) -> tuple[str, datetime, datetime, str]:
        nonlocal max_end_dt
        if sp.span_id in span_meta:
            return span_meta[sp.span_id]
        run_id = _deterministic_uuid("span", trace.trace_id, sp.span_id)
        parent_id = root_id
        parent_dt = root_dt
        parent_dotted = root_dotted
        if (
            sp.parent_span_id
            and sp.parent_span_id in spans_by_id
            and sp.parent_span_id not in visiting
        ):
            visiting.add(sp.span_id)
            parent_id, parent_dt, _, parent_dotted = _resolve_span_chain(spans_by_id[sp.parent_span_id], visiting)
            visiting.discard(sp.span_id)

        start_dt, end_dt = _compute_span_times(sp, root_dt, parent_dt)
        if end_dt > max_end_dt:
            max_end_dt = end_dt
        dotted = f"{parent_dotted}.{_dotted_segment(start_dt, run_id)}"
        span_meta[sp.span_id] = (run_id, start_dt, end_dt, dotted)

        matched_call = matched_calls_by_span.get(sp.span_id)
        run_type = _map_span_run_type(sp.component, sp.operation, matched_call)
        if run_type not in _VALID_RUN_TYPES:
            run_type = "chain"

        if sp.inputs or sp.outputs:
            raw_in = dict(sp.inputs)
            raw_out = dict(sp.outputs)
        else:
            raw_in, raw_out = _split_legacy_attributes(sp.attributes or {})

        err_msg = _scrub_string(sp.error)[:500] if (sp.error and sp.status == "error") else None
        tags_list = [f"component:{sp.component}", f"status:{sp.status}"]
        if matched_call is not None:
            tags_list.extend([f"provider:{matched_call.provider}", f"role:{matched_call.role}"])

        display_name = f"{sp.component}.{sp.operation}"
        if run_type == "llm":
            model_lbl = str(raw_in.get("model") or (matched_call.model if matched_call else sp.attributes.get("model", "")))
            role_lbl = str(raw_in.get("role") or (matched_call.role if matched_call else sp.attributes.get("role", "")))
            if model_lbl:
                display_name = f"{model_lbl} ({role_lbl})" if role_lbl else model_lbl
            in_obj, out_obj, extra_obj = _build_llm_run_fields(
                name=display_name,
                span_inputs=raw_in,
                span_outputs=raw_out,
                call=matched_call,
                scrub_content=scrub_content,
                thread_id=thread_id,
                trace_id=trace.trace_id,
                span_id=sp.span_id,
            )
            if not err_msg and matched_call is not None and not matched_call.ok and matched_call.error:
                err_msg = _scrub_string(matched_call.error)[:500]
        else:
            in_obj = _sanitize_payload(raw_in, scrub_content=scrub_content)
            out_obj = _sanitize_payload(raw_out, scrub_content=scrub_content)
            out_obj.setdefault("status", sp.status)
            out_obj.setdefault("duration_ms", round(float(sp.duration_ms), 3))
            meta_obj: dict[str, Any] = {
                "thread_id": thread_id,
                "kairo_trace_id": trace.trace_id,
                "kairo_span_id": sp.span_id,
                "component": sp.component,
                "operation": sp.operation,
                "span_status": sp.status,
                "start_offset_ms": round(float(sp.start_offset_ms), 3),
                "duration_ms": round(float(sp.duration_ms), 3),
            }
            if matched_call is not None:
                meta_obj["ls_provider"] = matched_call.provider
                meta_obj["ls_model_name"] = matched_call.model
                meta_obj["equiv_usd"] = float(matched_call.equiv_usd)
                meta_obj["usage_metadata"] = _build_usage_metadata(matched_call)
                if not err_msg and not matched_call.ok and matched_call.error:
                    err_msg = _scrub_string(matched_call.error)[:500]
            extra_obj = {
                "runtime": _RUNTIME_INFO,
                "metadata": redact_dict(meta_obj),
            }

        run_status = "error" if (sp.status == "error" or (matched_call is not None and not matched_call.ok)) else "success"
        child_runs.append(
            {
                "id": run_id,
                "trace_id": root_id,
                "parent_run_id": parent_id,
                "dotted_order": dotted,
                "name": display_name,
                "run_type": run_type,
                "start_time": _iso_us_z(start_dt),
                "end_time": _iso_us_z(end_dt),
                "session_name": project_name,
                "status": run_status,
                "events": _build_events(start_dt, end_dt, sp.events, error=err_msg),
                "inputs": in_obj,
                "outputs": out_obj,
                "error": err_msg,
                "tags": tags_list,
                "extra": extra_obj,
            }
        )
        return run_id, start_dt, end_dt, dotted

    for sp in ordered_spans:
        _resolve_span_chain(sp, set())

    # Only emit standalone CallTelemetry runs when NO corresponding TraceSpan exists (e.g. legacy 0-span traces)
    for idx, call in enumerate(unmatched_calls):
        call_id = _deterministic_uuid("call", trace.trace_id, str(idx), call.provider, call.model, call.role)
        start_dt = root_dt + timedelta(microseconds=idx + 1)
        end_dt = max(start_dt, start_dt + timedelta(microseconds=max(0, int(round(max(0.0, float(call.wall_ms)) * 1000.0)))))
        if end_dt > max_end_dt:
            max_end_dt = end_dt
        rtype = _call_run_type(call)
        err_msg = _scrub_string(call.error)[:500] if (not call.ok and call.error) else None
        if rtype == "llm":
            in_obj, out_obj, extra_obj = _build_llm_run_fields(
                name=f"{call.model} ({call.role})",
                span_inputs={"provider": call.provider, "model": call.model, "role": call.role},
                span_outputs={"ok": call.ok, "finish_reason": call.finish_reason, "reasoning_tokens": call.reasoning_tokens},
                call=call,
                scrub_content=scrub_content,
                thread_id=thread_id,
                trace_id=trace.trace_id,
                span_id="",
            )
            display_name = f"{call.model} ({call.role})"
        else:
            in_obj = {"provider": call.provider, "model": call.model, "role": call.role}
            out_obj = {"ok": call.ok, "equiv_usd": float(call.equiv_usd)}
            extra_obj = {
                "runtime": _RUNTIME_INFO,
                "metadata": redact_dict(
                    {
                        "thread_id": thread_id,
                        "kairo_trace_id": trace.trace_id,
                        "ls_provider": call.provider,
                        "ls_model_name": call.model,
                        "equiv_usd": float(call.equiv_usd),
                        "usage_metadata": _build_usage_metadata(call),
                    }
                ),
            }
            display_name = f"{call.provider}/{call.model} ({call.role})"

        child_runs.append(
            {
                "id": call_id,
                "trace_id": root_id,
                "parent_run_id": root_id,
                "dotted_order": f"{root_dotted}.{_dotted_segment(start_dt, call_id)}",
                "name": display_name,
                "run_type": rtype,
                "start_time": _iso_us_z(start_dt),
                "end_time": _iso_us_z(end_dt),
                "session_name": project_name,
                "status": "error" if err_msg else "success",
                "events": _build_events(start_dt, end_dt, error=err_msg),
                "inputs": in_obj,
                "outputs": out_obj,
                "error": err_msg,
                "tags": [f"provider:{call.provider}", f"role:{call.role}", "legacy_unlinked"],
                "extra": extra_obj,
            }
        )

    # Guarantee parent end_time strictly covers every descendant's end_time.
    run_end_map: dict[str, datetime] = {r["id"]: _parse_utc_iso(r["end_time"]) for r in child_runs}
    parent_map: dict[str, str | None] = {r["id"]: r["parent_run_id"] for r in child_runs}
    for r in child_runs:
        child_end = run_end_map[r["id"]]
        pid = parent_map.get(r["id"])
        while pid and pid != root_id:
            if pid in run_end_map and child_end > run_end_map[pid]:
                run_end_map[pid] = child_end
            pid = parent_map.get(pid)
    for r in child_runs:
        new_end = run_end_map[r["id"]]
        if new_end > _parse_utc_iso(r["end_time"]):
            r["end_time"] = _iso_us_z(new_end)
            if r.get("events"):
                r["events"][-1]["time"] = _iso_us_z(new_end)
        if new_end > max_end_dt:
            max_end_dt = new_end

    root_run: dict[str, Any] = {
        "id": root_id,
        "trace_id": root_id,
        "dotted_order": root_dotted,
        "name": "kairo.infer",
        "run_type": "chain",
        "start_time": _iso_us_z(root_dt),
        "end_time": _iso_us_z(max_end_dt),
        "session_name": project_name,
        "status": "success",
        "events": _build_events(root_dt, max_end_dt),
        "inputs": redact_dict(root_inputs),
        "outputs": redact_dict(root_outputs),
        "tags": tags,
        "extra": {
            "runtime": _RUNTIME_INFO,
            "metadata": root_metadata,
        },
    }
    return [root_run, *child_runs]


def span_tree_to_langsmith_runs(
    *,
    trace_id: str,
    name: str,
    run_type: str = "chain",
    started_at: str,
    wall_ms: float,
    project_name: str,
    session_id: str = "",
    request_id: str = "",
    environment: str = "local",
    run_tag: str = "",
    inputs: dict[str, Any] | None = None,
    outputs: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    spans: list[TraceSpan] | None = None,
    tags: list[str] | None = None,
    error: str | None = None,
    scrub_content: bool = False,
) -> list[dict[str, Any]]:
    """Convert non-infer API operations (e.g. STT transcription, media upload) into a full LangSmith trace."""
    root_dt = _parse_utc_iso(started_at)
    max_end_dt = root_dt + timedelta(microseconds=max(0, int(round(max(0.0, float(wall_ms)) * 1000.0))))
    root_id = _deterministic_uuid("op", trace_id)
    root_dotted = _dotted_segment(root_dt, root_id)
    thread_id = (session_id or request_id or trace_id).strip()
    ordered_spans = sorted(spans or [], key=lambda s: (float(s.start_offset_ms), s.span_id))
    spans_by_id = {sp.span_id: sp for sp in ordered_spans}

    child_runs: list[dict[str, Any]] = []
    span_meta: dict[str, tuple[str, datetime, str]] = {}

    def _walk(sp: TraceSpan, visiting: set[str]) -> tuple[str, datetime, str]:
        nonlocal max_end_dt
        if sp.span_id in span_meta:
            return span_meta[sp.span_id]
        run_id = _deterministic_uuid("op_span", trace_id, sp.span_id)
        parent_id, parent_dt, parent_dotted = root_id, root_dt, root_dotted
        if sp.parent_span_id and sp.parent_span_id in spans_by_id and sp.parent_span_id not in visiting:
            visiting.add(sp.span_id)
            parent_id, parent_dt, parent_dotted = _walk(spans_by_id[sp.parent_span_id], visiting)
            visiting.discard(sp.span_id)
        start_dt, end_dt = _compute_span_times(sp, root_dt, parent_dt)
        if end_dt > max_end_dt:
            max_end_dt = end_dt
        dotted = f"{parent_dotted}.{_dotted_segment(start_dt, run_id)}"
        span_meta[sp.span_id] = (run_id, start_dt, dotted)

        if sp.inputs or sp.outputs:
            raw_in, raw_out = dict(sp.inputs), dict(sp.outputs)
        else:
            raw_in, raw_out = _split_legacy_attributes(sp.attributes or {})
        err_msg = _scrub_string(sp.error)[:500] if (sp.error and sp.status == "error") else None
        child_runs.append(
            {
                "id": run_id,
                "trace_id": root_id,
                "parent_run_id": parent_id,
                "dotted_order": dotted,
                "name": f"{sp.component}.{sp.operation}",
                "run_type": _map_span_run_type(sp.component, sp.operation),
                "start_time": _iso_us_z(start_dt),
                "end_time": _iso_us_z(end_dt),
                "session_name": project_name,
                "status": "error" if sp.status == "error" else "success",
                "events": _build_events(start_dt, end_dt, sp.events, error=err_msg),
                "inputs": _sanitize_payload(raw_in, scrub_content=scrub_content),
                "outputs": {
                    **_sanitize_payload(raw_out, scrub_content=scrub_content),
                    "status": sp.status,
                    "duration_ms": round(float(sp.duration_ms), 3),
                },
                "error": err_msg,
                "tags": [f"component:{sp.component}", f"status:{sp.status}"],
                "extra": {
                    "runtime": _RUNTIME_INFO,
                    "metadata": redact_dict(
                        {
                            "thread_id": thread_id,
                            "kairo_trace_id": trace_id,
                            "kairo_span_id": sp.span_id,
                            "start_offset_ms": round(float(sp.start_offset_ms), 3),
                            "duration_ms": round(float(sp.duration_ms), 3),
                        }
                    ),
                },
            }
        )
        return run_id, start_dt, dotted

    for sp in ordered_spans:
        _walk(sp, set())

    err_root = _scrub_string(error)[:500] if error else None
    root_meta = redact_dict(
        {
            "thread_id": thread_id,
            "kairo_trace_id": trace_id,
            "request_id": request_id,
            "session_id": session_id,
            "environment": environment,
            "run_tag": run_tag,
            "wall_ms": round(float(wall_ms), 3),
            **(metadata or {}),
        }
    )
    root_run: dict[str, Any] = {
        "id": root_id,
        "trace_id": root_id,
        "dotted_order": root_dotted,
        "name": name,
        "run_type": run_type if run_type in _VALID_RUN_TYPES else "chain",
        "start_time": _iso_us_z(root_dt),
        "end_time": _iso_us_z(max_end_dt),
        "session_name": project_name,
        "status": "error" if err_root else "success",
        "events": _build_events(root_dt, max_end_dt, error=err_root),
        "inputs": _sanitize_payload(inputs or {}, scrub_content=scrub_content),
        "outputs": _sanitize_payload(outputs or {}, scrub_content=scrub_content),
        "error": err_root,
        "tags": [f"env:{environment or 'local'}", *(tags or [])],
        "extra": {
            "runtime": _RUNTIME_INFO,
            "metadata": root_meta,
        },
    }
    return [root_run, *child_runs]


class LangSmithClient:
    """Thread-safe REST client for LangSmith `/api/v1/runs/batch` ingestion."""

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str = "https://api.smith.langchain.com",
        workspace_id: str = "",
        timeout_s: float = 8.0,
    ) -> None:
        self._api_key = api_key.strip()
        self._endpoint = (endpoint.strip() or "https://api.smith.langchain.com").rstrip("/")
        self._workspace_id = workspace_id.strip()
        self._timeout_s = float(timeout_s)
        self._tls = threading.local()

    def _session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": "KAIRO-Engine/4.0"})
            adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4)
            sess.mount("https://", adapter)
            self._tls.session = sess
        return sess

    def _headers(self) -> dict[str, str]:
        headers = {
            "x-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        if self._workspace_id:
            headers["x-tenant-id"] = self._workspace_id
        return headers

    def post_batch(self, runs: list[dict[str, Any]]) -> dict[str, Any]:
        if not runs:
            return {"posted": 0, "chunks": 0}
        url = f"{self._endpoint}/api/v1/runs/batch"
        posted = 0
        chunks = 0
        for start in range(0, len(runs), _BATCH_CHUNK_SIZE):
            chunk = runs[start : start + _BATCH_CHUNK_SIZE]
            payload = {"post": chunk, "patch": []}
            last_err = ""
            for attempt in range(2):
                try:
                    resp = self._session().post(
                        url,
                        headers=self._headers(),
                        json=payload,
                        timeout=self._timeout_s,
                    )
                except requests.RequestException as exc:
                    last_err = _scrub_string(f"{type(exc).__name__}: {exc}")[:160]
                    if attempt == 0:
                        time.sleep(0.3)
                        continue
                    raise RuntimeError(f"LangSmith request failed: {last_err}") from exc

                if resp.status_code in (429, 502, 503, 504) and attempt == 0:
                    time.sleep(0.3)
                    continue

                if resp.status_code not in (200, 201, 202, 204):
                    detail = _scrub_string((resp.text or "")[:180])
                    raise RuntimeError(f"LangSmith HTTP {resp.status_code}: {detail}")

                posted += len(chunk)
                chunks += 1
                break
        return {"posted": posted, "chunks": chunks}


class LangSmithBridge:
    """Optional async batch exporter mirroring KAIRO traces to LangSmith without hot-path lag."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: LangSmithTransportProtocol | None = None,
        sync_write: bool | None = None,
        max_queue: int = 500,
    ) -> None:
        self._agent_id = (settings.langsmith_agent_id or "").strip().lower()
        self._default_env = settings.resolved_env
        self._project = (settings.langsmith_project or "kairo-orchestrator").strip()
        self._endpoint = (settings.langsmith_endpoint or "https://api.smith.langchain.com").strip().rstrip("/")
        self._scrub_content = settings.langsmith_scrub_enabled
        self._sync_write = settings.kairo_langsmith_sync_write if sync_write is None else bool(sync_write)
        self._client: LangSmithTransportProtocol | None = None
        if client is not None:
            self._client = client
        elif settings.langsmith_enabled:
            self._client = LangSmithClient(
                api_key=settings.resolved_langsmith_api_key,
                endpoint=self._endpoint,
                workspace_id=settings.langsmith_workspace_id,
                timeout_s=settings.kairo_langsmith_timeout_s,
            )

        self._queue: queue.Queue[tuple[str, Any] | None] = queue.Queue(maxsize=max_queue)
        self._stats_lock = threading.Lock()
        self._healthy = self._client is not None
        self._exported_traces = 0
        self._exported_runs = 0
        self._errors = 0
        self._last_error = ""
        self._worker: threading.Thread | None = None

        if self._client is not None:
            if not self._sync_write:
                self._worker = threading.Thread(
                    target=self._run_writer,
                    name="kairo-langsmith-writer",
                    daemon=True,
                )
                self._worker.start()
            log_event(
                "langsmith",
                "tracing_enabled",
                agent_id=self._agent_id,
                project=self.resolve_session_name(self._default_env),
                endpoint=self._endpoint,
                scrub_content=self._scrub_content,
                sync_write=self._sync_write,
            )
        else:
            log_event("langsmith", "tracing_disabled")

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @property
    def project_name(self) -> str:
        return self.resolve_session_name(self._default_env)

    def resolve_session_name(self, environment: str = "") -> str:
        if self._agent_id:
            env_low = (environment or self._default_env or "local").strip().lower()
            if env_low in ("production", "prod"):
                return f"{self._agent_id}-production"
            if env_low in ("staging", "stage"):
                return f"{self._agent_id}-staging"
            if env_low in ("development", "dev"):
                return f"{self._agent_id}-development"
            return f"{self._agent_id}-local"
        return self._project

    def _export_item(self, kind: str, payload: Any) -> bool:
        if self._client is None:
            return False
        trace_id = ""
        try:
            if kind == "trace":
                trace: TelemetryTrace = payload
                trace_id = trace.trace_id
                runs = trace_to_langsmith_runs(
                    trace,
                    project_name=self.resolve_session_name(trace.environment),
                    scrub_content=self._scrub_content,
                )
            else:
                kwargs: dict[str, Any] = dict(payload)
                trace_id = str(kwargs.get("trace_id") or "")
                env = str(kwargs.get("environment") or self._default_env)
                runs = span_tree_to_langsmith_runs(
                    project_name=self.resolve_session_name(env),
                    scrub_content=self._scrub_content,
                    **kwargs,
                )
            res = self._client.post_batch(runs)
            posted = int(res.get("posted", len(runs)))
            with self._stats_lock:
                self._healthy = True
                self._exported_traces += 1
                self._exported_runs += posted
            return True
        except Exception as exc:
            err = _scrub_string(f"{type(exc).__name__}: {exc}")[:180]
            with self._stats_lock:
                self._healthy = False
                self._errors += 1
                self._last_error = err
            log_event(
                "langsmith",
                "trace_export_failed",
                level=logging.WARNING,
                trace_id=trace_id,
                error=err,
            )
            return False

    def _run_writer(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                kind, payload = item
                self._export_item(kind, payload)
            finally:
                self._queue.task_done()

    def _enqueue_item(self, kind: str, payload: Any, trace_id: str) -> bool:
        if self._client is None:
            return False
        if self._sync_write:
            return self._export_item(kind, payload)
        try:
            self._queue.put_nowait((kind, payload))
            return True
        except queue.Full:
            with self._stats_lock:
                self._healthy = False
                self._errors += 1
                self._last_error = "langsmith_write_queue_full"
            log_event("langsmith", "write_queue_full", level=logging.WARNING, trace_id=trace_id)
            return False

    def enqueue_trace(self, trace: TelemetryTrace) -> bool:
        return self._enqueue_item("trace", trace, trace.trace_id)

    def enqueue_component_trace(self, **kwargs: Any) -> bool:
        return self._enqueue_item("op", kwargs, str(kwargs.get("trace_id") or ""))

    def flush(self, timeout_s: float = 5.0) -> bool:
        if self._client is None or self._sync_write or self._worker is None:
            return True
        deadline = time.monotonic() + max(0.0, timeout_s)
        while not self._queue.empty() and time.monotonic() < deadline:
            time.sleep(0.02)
        with self._queue.all_tasks_done:
            while self._queue.unfinished_tasks:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._queue.all_tasks_done.wait(timeout=remaining)
        return True

    def close(self, timeout_s: float = 5.0) -> None:
        self.flush(timeout_s=timeout_s)
        if self._worker is not None and self._worker.is_alive():
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            self._worker.join(timeout=max(0.5, timeout_s))

    def backend_info(self) -> dict[str, Any]:
        with self._stats_lock:
            healthy = self._healthy
            exported_traces = self._exported_traces
            exported_runs = self._exported_runs
            errors = self._errors
            last_error = self._last_error
        return {
            "enabled": self.enabled,
            "agent_id": self._agent_id if self.enabled else "",
            "project": self.resolve_session_name(self._default_env) if self.enabled else "",
            "endpoint": self._endpoint if self.enabled else "",
            "scrub_content": self._scrub_content,
            "sync_write": self._sync_write,
            "healthy": healthy,
            "pending_traces": self._queue.qsize(),
            "exported_traces": exported_traces,
            "exported_runs": exported_runs,
            "errors": errors,
            "last_error": last_error,
        }


class LangSmithMirrorStore:
    """Transparent trace-store decorator mirroring saved TelemetryTrace objects to LangSmith."""

    def __init__(self, inner: Any, bridge: LangSmithBridge) -> None:
        self._inner = inner
        self._bridge = bridge

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def save(self, trace: TelemetryTrace) -> None:
        self._inner.save(trace)
        self._bridge.enqueue_trace(trace)

    def flush(self, timeout_s: float = 5.0) -> bool:
        inner_ok = True
        if hasattr(self._inner, "flush"):
            inner_ok = bool(self._inner.flush(timeout_s=timeout_s))
        ls_ok = self._bridge.flush(timeout_s=timeout_s)
        return inner_ok and ls_ok

    def close(self, timeout_s: float = 5.0) -> None:
        if hasattr(self._inner, "close"):
            self._inner.close(timeout_s=timeout_s)
        self._bridge.close(timeout_s=timeout_s)
