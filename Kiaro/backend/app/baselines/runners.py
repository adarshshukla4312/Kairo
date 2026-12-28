"""Steel-manned fixed baselines (FIXED_SMALL, FIXED_LARGE_SERIAL, OLD_SERIAL_KAIRO)."""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from app.contracts import (
    BaselineResult,
    BudgetEnvelope,
    CallTelemetry,
    ControlPlaneSignals,
    CostBreakdown,
    DagNodeState,
    EmbeddingGateScores,
    ExecutionPlan,
    InputMode,
    PolicyMode,
    SecurityVerdict,
    TelemetryTrace,
)
from app.engine.confidence import calibrated_confidence
from app.engine.orchestrator import SYSTEM_CONCISE, GuardSeam, ProviderSeam
from app.providers.hub import safe_parse_json
from app.telemetry.logging import ctx_environment, ctx_request_id, ctx_run_tag, ctx_session_id, log_event
from app.telemetry.tracing import RunSpanRecorder, bind_request_context, new_request_id, trace_span
from app.tools.local_tools import speculative_local_prefetch

BaselineName = Literal["FIXED_SMALL", "FIXED_LARGE_DIRECT", "FIXED_LARGE_SERIAL", "OLD_SERIAL_KAIRO"]

SYSTEM_PLAIN_BASELINE = "You are a helpful, concise AI assistant. Answer directly in 2-4 short sentences."


def _build_baseline_trace(
    *,
    arch: str,
    query: str,
    answer: str,
    wall_ms: float,
    sla_ms: float,
    calls: list[CallTelemetry],
    security: SecurityVerdict,
    signals: ControlPlaneSignals,
    verified: bool,
    escalated: bool,
    blocked: bool,
    stop_reason: str,
    prefetch: dict[str, Any] | None = None,
    web_res: list[dict[str, str]] | None = None,
    verdict_pass: bool | None = None,
    recorder: RunSpanRecorder | None = None,
    router_model: str = "",
) -> TelemetryTrace:
    prefetch = prefetch or {}
    web_res = web_res or []
    llm_usd = sum(c.equiv_usd for c in calls if c.provider in ("groq", "sarvam", "openrouter") and c.role != "security_guard")
    router_usd = sum(c.equiv_usd for c in calls if c.provider in ("cloudflare", "nace_drex") or c.role == "router")
    search_usd = sum(c.equiv_usd for c in calls if c.provider in ("tavily", "firecrawl") or c.role == "web_search")
    tot_usd = sum(c.equiv_usd for c in calls)
    tot_tok = sum(c.prompt_tokens + c.completion_tokens for c in calls)
    r_tok = sum(c.reasoning_tokens for c in calls)
    llm_n = sum(1 for c in calls if c.provider in ("groq", "sarvam", "openrouter") and c.role != "security_guard")

    primary_tel = next((c for c in calls if c.role == "primary"), None)
    r_ratio = (primary_tel.reasoning_tokens / max(primary_tel.completion_tokens, 1)) if primary_tel else 0.0
    conf = calibrated_confidence(
        {
            "high_risk": round(signals.high_risk, 4),
            "irreducible_ambiguity": round(signals.irreducible_ambiguity, 4),
            "complexity": round(signals.complexity_score, 4),
            "router_entropy": round(signals.router_entropy, 4),
            "trap_risk": round(signals.trap_risk, 4),
            "reasoning_ratio": round(r_ratio, 4),
            "tool_match": 0.5,
            "kb_grounded": int(bool(prefetch.get("kb_hits"))),
            "web_grounded": int(bool(web_res)),
            "verified": int(verified),
            "cross_family_agree": (1 if verdict_pass else 0) if verdict_pass is not None else -1,
            "escalated": int(escalated),
            "truncated": int(primary_tel.finish_reason == "length") if primary_tel else 0,
            "call_ok": primary_tel.ok if primary_tel is not None else (not blocked),
        },
        answer,
    )

    plan_map = {
        "FIXED_SMALL": ExecutionPlan.P2_FAST_SINGLE,
        "FIXED_LARGE_DIRECT": ExecutionPlan.P3_REASON_SINGLE,
        "OLD_SERIAL_KAIRO": ExecutionPlan.P3_REASON_SINGLE if not verified else ExecutionPlan.P4_SPEC_PARALLEL_VERIFY,
        "FIXED_LARGE_SERIAL": ExecutionPlan.P4_SPEC_PARALLEL_VERIFY,
    }
    plan = ExecutionPlan.P0_BLOCK if blocked else plan_map.get(arch, ExecutionPlan.P2_FAST_SINGLE)
    band = "B0_ZERO" if blocked else ("B2_FAST" if arch == "FIXED_SMALL" else ("B4_CRITICAL" if verified else "B3_BALANCED"))

    dag_nodes: list[DagNodeState] = []
    if arch in ("FIXED_SMALL", "FIXED_LARGE_DIRECT"):
        dag_nodes.append(DagNodeState(id="guard", label="Prompt Guard 22M", status="skipped", latency_ms=0.0, detail=f"Skipped by {arch}"))
    else:
        dag_nodes.append(
            DagNodeState(
                id="guard",
                label="Prompt Guard 22M",
                status="blocked" if blocked else "succeeded",
                latency_ms=security.latency_ms,
                detail=f"p_mal={security.malicious_prob:.2f}",
            )
        )
    router_call = next((c for c in calls if c.role == "router"), None)
    dag_nodes.append(
        DagNodeState(
            id="clef",
            label="Clef-Omni (Serial)" if router_call else "Intent Router",
            status="succeeded" if router_call else "skipped",
            latency_ms=router_call.wall_ms if router_call else 0.0,
            detail="Serial cloud router" if router_call else f"Skipped by {arch}",
        )
    )
    if not blocked:
        dag_nodes.append(
            DagNodeState(
                id="exec",
                label=arch,
                status="escalated" if escalated else "succeeded",
                latency_ms=sum(c.wall_ms for c in calls if c.provider in ("groq", "openrouter")),
                detail=stop_reason,
            )
        )

    citations = [{"title": h["title"], "kind": "kb", "snippet": h["text"][:140]} for h in prefetch.get("kb_hits", [])]
    citations.extend({"title": w.get("title", "Web"), "kind": "web", "url": w.get("url", ""), "snippet": w.get("content", "")[:140]} for w in web_res)

    return TelemetryTrace(
        trace_id=recorder.trace_id if recorder else f"tr_base_{arch.lower()}_{uuid.uuid4().hex[:8]}",
        created_at=datetime.now(timezone.utc).isoformat(),
        request_id=recorder.request_id if recorder else "",
        session_id=recorder.session_id if recorder else "",
        environment=recorder.environment if recorder else (ctx_environment.get() or "local"),
        run_tag=recorder.run_tag if recorder else ctx_run_tag.get(),
        router_model=router_model,
        query=query,
        input_mode=InputMode.TEXT,
        policy_mode=PolicyMode.AUTO,
        answer=answer,
        action_taken="block" if blocked else "answer",
        plan=plan,
        band=band,
        stop_reason=stop_reason,
        blocked=blocked,
        abstained=blocked,
        verified=verified,
        escalated=escalated,
        hedged=False,
        cross_family_agree=verdict_pass,
        reconcile_note=f"fixed_baseline:{arch}",
        wall_ms=wall_ms,
        under_sla=wall_ms <= sla_ms,
        sla_ms=sla_ms,
        confidence=conf,
        cost=CostBreakdown(
            llm_usd=round(llm_usd, 7),
            router_usd=round(router_usd, 7),
            search_usd=round(search_usd, 7),
            total_equiv_usd=round(tot_usd, 7),
            actual_usd=0.0,
        ),
        total_tokens=tot_tok,
        reasoning_tokens=r_tok,
        llm_calls=llm_n,
        security=security,
        gates=EmbeddingGateScores(gates_loaded=False),
        signals=signals,
        budget=BudgetEnvelope(
            plan=plan,
            band=band,  # type: ignore[arg-type]
            max_completion_tokens=420 if arch == "FIXED_SMALL" else 560,
            reasoning_effort="low" if arch == "FIXED_SMALL" else "medium",
            sla_ms=sla_ms,
            verify_enabled=verified,
            reason=f"fixed_baseline:{arch}",
        ),
        calls=calls,
        spans=recorder.spans() if recorder else [],
        dag_nodes=dag_nodes,
        citations=citations,
        tool_outputs={
            "baseline_arch": arch,
            "calc_hits": prefetch.get("calc_hits", []),
            "unit_hits": prefetch.get("unit_hits", []),
            "web_results": web_res,
        },
    )


def _format_baseline_ev(prefetch: dict[str, Any], web_res: list[dict[str, str]]) -> str:
    parts: list[str] = []
    if prefetch.get("calc_hits"):
        parts.append("Calculator: " + json.dumps(prefetch["calc_hits"]))
    if prefetch.get("unit_hits"):
        parts.append("Units: " + json.dumps(prefetch["unit_hits"]))
    if prefetch.get("kb_hits"):
        parts.append("KB: " + " | ".join(h["text"] for h in prefetch["kb_hits"]))
    if web_res:
        parts.append("Web: " + " | ".join(f"[{r.get('title', '')}] {r.get('content', '')}" for r in web_res))
    return "\n".join(parts)


class BaselineRunner:
    def __init__(
        self,
        *,
        hub: ProviderSeam,
        guard: GuardSeam,
        sla_ms: float = 2000.0,
        compare_large_model: str = "deepseek/deepseek-chat-v3-0324",
    ) -> None:
        self._hub = hub
        self._guard = guard
        self._sla_ms = sla_ms
        self._compare_large_model = compare_large_model

    def run(self, query: str, baseline: BaselineName = "FIXED_LARGE_DIRECT") -> BaselineResult:
        trace_id = f"tr_base_{baseline.lower()}_{uuid.uuid4().hex[:8]}"
        recorder = RunSpanRecorder(
            trace_id=trace_id,
            request_id=ctx_request_id.get() or new_request_id(),
            session_id=ctx_session_id.get(),
            environment=ctx_environment.get() or "local",
            run_tag=ctx_run_tag.get(),
        )
        with bind_request_context(
            request_id=recorder.request_id,
            trace_id=trace_id,
            session_id=recorder.session_id,
            environment=recorder.environment,
            run_tag=recorder.run_tag,
            recorder=recorder,
        ):
            with trace_span("baseline", baseline, attributes={"baseline": baseline}) as b_sp:
                res = self._run_inner(query, baseline, recorder)
                b_sp.set_attributes(
                    plan=res.plan,
                    under_sla=res.under_sla,
                    llm_calls=res.llm_calls,
                    total_tokens=res.total_tokens,
                    total_equiv_usd=res.total_equiv_usd,
                    stop_reason=res.stop_reason,
                )
            if res.trace is not None:
                res.trace.spans = recorder.spans()
            log_event(
                "baseline",
                "run_complete",
                baseline=baseline,
                duration_ms=res.wall_ms,
                under_sla=res.under_sla,
                llm_calls=res.llm_calls,
                total_tokens=res.total_tokens,
                total_equiv_usd=res.total_equiv_usd,
                stop_reason=res.stop_reason,
            )
            return res

    def _run_inner(self, query: str, baseline: BaselineName, recorder: RunSpanRecorder) -> BaselineResult:
        t0 = time.perf_counter()
        calls: list[CallTelemetry] = []

        if baseline == "FIXED_LARGE_DIRECT":
            ans, tel = self._hub.call_openrouter_chat(
                self._compare_large_model,
                [{"role": "system", "content": SYSTEM_PLAIN_BASELINE}, {"role": "user", "content": query}],
                role="primary",
                max_tokens=420,
                timeout=15.0,
            )
            calls.append(tel)
            wall = round((time.perf_counter() - t0) * 1000.0, 1)
            trace = _build_baseline_trace(
                arch="FIXED_LARGE_DIRECT",
                query=query,
                answer=ans,
                wall_ms=wall,
                sla_ms=self._sla_ms,
                calls=calls,
                security=SecurityVerdict(status="skipped_unavailable", engine="skipped"),
                signals=ControlPlaneSignals(skipped_clef=True, complexity_score=0.5, router_entropy=0.5),
                verified=False,
                escalated=False,
                blocked=False,
                stop_reason="single_large_pass",
                recorder=recorder,
                router_model="baseline_skipped",
            )
            return BaselineResult(
                arch="FIXED_LARGE_DIRECT",
                answer=ans,
                plan="FIXED_LARGE_DIRECT",
                wall_ms=wall,
                under_sla=wall <= self._sla_ms,
                total_equiv_usd=round(sum(c.equiv_usd for c in calls), 7),
                total_tokens=sum(c.prompt_tokens + c.completion_tokens for c in calls),
                reasoning_tokens=sum(c.reasoning_tokens for c in calls),
                llm_calls=1,
                verified=False,
                escalated=False,
                stop_reason="single_large_pass",
                calls=calls,
                trace=trace,
            )

        if baseline == "FIXED_SMALL":
            ans, tel = self._hub.call_groq_chat(
                "openai/gpt-oss-20b",
                [{"role": "system", "content": SYSTEM_PLAIN_BASELINE}, {"role": "user", "content": query}],
                role="primary",
                reasoning_effort="low",
                max_completion_tokens=420,
            )
            calls.append(tel)
            wall = round((time.perf_counter() - t0) * 1000.0, 1)
            trace = _build_baseline_trace(
                arch="FIXED_SMALL",
                query=query,
                answer=ans,
                wall_ms=wall,
                sla_ms=self._sla_ms,
                calls=calls,
                security=SecurityVerdict(status="skipped_unavailable", engine="skipped"),
                signals=ControlPlaneSignals(skipped_clef=True, complexity_score=0.2, router_entropy=0.2),
                verified=False,
                escalated=False,
                blocked=False,
                stop_reason="single_pass",
                recorder=recorder,
                router_model="baseline_skipped",
            )
            return BaselineResult(
                arch="FIXED_SMALL",
                answer=ans,
                plan="FIXED_SMALL",
                wall_ms=wall,
                under_sla=wall <= self._sla_ms,
                total_equiv_usd=round(sum(c.equiv_usd for c in calls), 7),
                total_tokens=sum(c.prompt_tokens + c.completion_tokens for c in calls),
                reasoning_tokens=sum(c.reasoning_tokens for c in calls),
                llm_calls=1,
                verified=False,
                escalated=False,
                stop_reason="single_pass",
                calls=calls,
                trace=trace,
            )

        sec = self._guard.inspect_input(query, source="direct_text")
        if sec.terminate_immediately:
            wall = round((time.perf_counter() - t0) * 1000.0, 1)
            ans_blk = sec.deterministic_reply or "Blocked by Security Guard."
            trace = _build_baseline_trace(
                arch=baseline,
                query=query,
                answer=ans_blk,
                wall_ms=wall,
                sla_ms=self._sla_ms,
                calls=calls,
                security=sec,
                signals=ControlPlaneSignals(skipped_clef=True, high_risk=1.0),
                verified=False,
                escalated=False,
                blocked=True,
                stop_reason="security_block",
                recorder=recorder,
                router_model="airgap_blocked",
            )
            return BaselineResult(
                arch=baseline,
                answer=ans_blk,
                plan=f"{baseline}_BLOCK",
                wall_ms=wall,
                under_sla=wall <= self._sla_ms,
                total_equiv_usd=0.0,
                total_tokens=0,
                reasoning_tokens=0,
                llm_calls=0,
                verified=False,
                escalated=False,
                stop_reason="security_block",
                calls=calls,
                trace=trace,
            )

        prefetch = speculative_local_prefetch(query)
        web_res: list[dict[str, str]] = []

        if baseline == "OLD_SERIAL_KAIRO":
            signals, t_cf = self._hub.call_clef(query)
            calls.append(t_cf)
            if signals.needs_web >= 0.60:
                web_res, t_w = self._hub.call_tavily(query, depth="basic", max_results=2, use_cache=True)
                calls.append(t_w)
            ev = _format_baseline_ev(prefetch, web_res)
            user_msg = f"{query}\n\n[Context]\n{ev}" if ev else query
            use_large = signals.high_risk >= 0.65 or signals.complexity_score >= 0.65 or signals.needs_web >= 0.60 or signals.needs_calc >= 0.65
            escalated = False
            if not use_large:
                ans, t_sm = self._hub.call_groq_chat(
                    "openai/gpt-oss-20b",
                    [{"role": "system", "content": SYSTEM_CONCISE}, {"role": "user", "content": user_msg}],
                    role="primary",
                    reasoning_effort="low",
                    max_completion_tokens=380,
                )
                calls.append(t_sm)
                if t_sm.finish_reason == "length" or signals.trap_risk >= 0.55:
                    escalated = True
                    ans, t_lg = self._hub.call_groq_chat(
                        "openai/gpt-oss-120b",
                        [{"role": "system", "content": SYSTEM_CONCISE}, {"role": "user", "content": user_msg}],
                        role="escalated",
                        reasoning_effort="low",
                        max_completion_tokens=560,
                    )
                    calls.append(t_lg)
            else:
                ans, t_lg = self._hub.call_groq_chat(
                    "openai/gpt-oss-120b",
                    [{"role": "system", "content": SYSTEM_CONCISE}, {"role": "user", "content": user_msg}],
                    role="primary",
                    reasoning_effort="medium",
                    max_completion_tokens=560,
                )
                calls.append(t_lg)

            verified = signals.high_risk >= 0.65 or escalated
            verdict_pass: bool | None = None
            if verified:
                v_txt_old, t_ver = self._hub.call_groq_chat(
                    "qwen/qwen3.8-27b",
                    [
                        {"role": "system", "content": 'Audit this answer. Return JSON only: {"verdict":"PASS"|"CAVEAT"|"CONTRADICT","reason":"short"}'},
                        {"role": "user", "content": f"Query: {query}\nDraft: {ans[:500]}"},
                    ],
                    role="verifier",
                    reasoning_effort="none",
                    max_completion_tokens=110,
                )
                calls.append(t_ver)
                verdict_pass = str(safe_parse_json(v_txt_old).get("verdict", "PASS")).upper() == "PASS"
            wall = round((time.perf_counter() - t0) * 1000.0, 1)
            trace = _build_baseline_trace(
                arch="OLD_SERIAL_KAIRO",
                query=query,
                answer=ans,
                wall_ms=wall,
                sla_ms=self._sla_ms,
                calls=calls,
                security=sec,
                signals=signals,
                verified=verified,
                escalated=escalated,
                blocked=False,
                stop_reason="serial_complete",
                prefetch=prefetch,
                web_res=web_res,
                verdict_pass=verdict_pass,
                recorder=recorder,
                router_model=t_cf.model if t_cf.ok else f"{t_cf.model}:fallback",
            )
            return BaselineResult(
                arch="OLD_SERIAL_KAIRO",
                answer=ans,
                plan="OLD_SERIAL",
                wall_ms=wall,
                under_sla=wall <= self._sla_ms,
                total_equiv_usd=round(sum(c.equiv_usd for c in calls), 7),
                total_tokens=sum(c.prompt_tokens + c.completion_tokens for c in calls),
                reasoning_tokens=sum(c.reasoning_tokens for c in calls),
                llm_calls=sum(1 for c in calls if c.provider in ("groq", "openrouter")),
                verified=verified,
                escalated=escalated,
                stop_reason="serial_complete",
                calls=calls,
                trace=trace,
            )

        # FIXED_LARGE_SERIAL
        if prefetch["recency_signal"]:
            web_res, t_w = self._hub.call_tavily(query, depth="basic", max_results=2, use_cache=True)
            calls.append(t_w)
        ev = _format_baseline_ev(prefetch, web_res)
        user_msg = f"{query}\n\n[Context]\n{ev}" if ev else query
        ans, t_lg = self._hub.call_groq_chat(
            "openai/gpt-oss-120b",
            [{"role": "system", "content": SYSTEM_CONCISE}, {"role": "user", "content": user_msg}],
            role="primary",
            reasoning_effort="medium",
            max_completion_tokens=560,
        )
        calls.append(t_lg)
        v_txt, t_ver = self._hub.call_groq_chat(
            "qwen/qwen3.8-27b",
            [
                {"role": "system", "content": 'Audit this answer. Return JSON only: {"verdict":"PASS"|"CAVEAT"|"CONTRADICT","reason":"short"}'},
                {"role": "user", "content": f"Query: {query}\nDraft: {ans[:500]}"},
            ],
            role="verifier",
            reasoning_effort="none",
            max_completion_tokens=110,
        )
        calls.append(t_ver)
        verdict = str(safe_parse_json(v_txt).get("verdict", "PASS")).upper()
        wall = round((time.perf_counter() - t0) * 1000.0, 1)
        trace = _build_baseline_trace(
            arch="FIXED_LARGE_SERIAL",
            query=query,
            answer=ans,
            wall_ms=wall,
            sla_ms=self._sla_ms,
            calls=calls,
            security=sec,
            signals=ControlPlaneSignals(skipped_clef=True, complexity_score=0.5, router_entropy=0.5),
            verified=True,
            escalated=False,
            blocked=False,
            stop_reason=f"serial_verify_{verdict.lower()}",
            prefetch=prefetch,
            web_res=web_res,
            verdict_pass=(verdict == "PASS"),
            recorder=recorder,
            router_model="baseline_skipped",
        )
        return BaselineResult(
            arch="FIXED_LARGE_SERIAL",
            answer=ans,
            plan="FIXED_LARGE_SERIAL",
            wall_ms=wall,
            under_sla=wall <= self._sla_ms,
            total_equiv_usd=round(sum(c.equiv_usd for c in calls), 7),
            total_tokens=sum(c.prompt_tokens + c.completion_tokens for c in calls),
            reasoning_tokens=sum(c.reasoning_tokens for c in calls),
            llm_calls=2,
            verified=True,
            escalated=False,
            stop_reason=f"serial_verify_{verdict.lower()}",
            calls=calls,
            trace=trace,
        )
