"""General baseline snapshot builder, diff engine, and Markdown renderer."""
from __future__ import annotations

import math
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

from app.contracts import (
    BaselineDiff,
    BaselineSnapshot,
    LatencyPercentiles,
    SignalDistribution,
)

_SIGNAL_KEYS: tuple[str, ...] = (
    "high_risk",
    "irreducible_ambiguity",
    "needs_calc",
    "needs_web",
    "needs_kb",
    "trap_risk",
    "complexity_score",
    "router_entropy",
    "is_incoherent",
    "needs_camera",
)


def _nearest_rank(ordered: list[float], pct: float) -> float:
    if not ordered:
        return 0.0
    idx = max(0, min(len(ordered) - 1, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def _percentiles(
    values: list[float],
    *,
    error_count: int = 0,
    fallback_count: int = 0,
    skipped_count: int = 0,
) -> LatencyPercentiles:
    if not values:
        return LatencyPercentiles(
            n=0,
            error_count=error_count,
            fallback_count=fallback_count,
            skipped_count=skipped_count,
        )
    ordered = sorted(float(v) for v in values)
    return LatencyPercentiles(
        n=len(ordered),
        mean_ms=round(sum(ordered) / len(ordered), 2),
        p50_ms=round(_nearest_rank(ordered, 0.50), 2),
        p95_ms=round(_nearest_rank(ordered, 0.95), 2),
        p99_ms=round(_nearest_rank(ordered, 0.99), 2),
        max_ms=round(ordered[-1], 2),
        error_count=error_count,
        fallback_count=fallback_count,
        skipped_count=skipped_count,
    )


def _signal_dist(values: list[float]) -> SignalDistribution:
    if not values:
        return SignalDistribution()
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    return SignalDistribution(
        n=n,
        mean=round(sum(ordered) / n, 4),
        p50=round(_nearest_rank(ordered, 0.50), 4),
        p95=round(_nearest_rank(ordered, 0.95), 4),
        above_half_rate=round(sum(1 for v in ordered if v >= 0.5) / n, 4),
    )


def build_baseline_snapshot(
    store: Any,
    *,
    name: str,
    environment: str | None = None,
    run_tag: str | None = None,
    router_model: str | None = None,
    input_mode: str | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int = 5000,
    source: str = "trace_store",
    local_component_metrics: dict[str, Any] | None = None,
    quality_metrics: dict[str, Any] | None = None,
) -> BaselineSnapshot:
    """Aggregate traces, spans, and component events into a reproducible BaselineSnapshot."""
    traces = store.list_traces_full(
        limit=limit,
        environment=environment,
        run_tag=run_tag,
        router_model=router_model,
        input_mode=input_mode,
        since=since,
        until=until,
    )
    events = store.list_events(
        limit=max(limit * 2, 1000),
        environment=environment,
        run_tag=run_tag,
        since=since,
        until=until,
    )
    filters = {
        k: v
        for k, v in {
            "environment": environment,
            "run_tag": run_tag,
            "router_model": router_model,
            "input_mode": input_mode,
            "since": since,
            "until": until,
            "limit": limit,
        }.items()
        if v is not None
    }
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    baseline_id = f"bl_{uuid.uuid4().hex[:10]}"

    # Group component events regardless of whether traces exist
    ev_durations: dict[str, list[float]] = defaultdict(list)
    ev_errors: Counter[str] = Counter()
    ev_fallbacks: Counter[str] = Counter()
    ev_skipped: Counter[str] = Counter()
    for ev in events:
        key = f"{ev.component}.{ev.operation}"
        ev_durations[key].append(float(ev.duration_ms))
        if ev.status == "error":
            ev_errors[key] += 1
        elif ev.status == "fallback":
            ev_fallbacks[key] += 1
        elif ev.status == "skipped":
            ev_skipped[key] += 1

    component_event_latencies = {
        key: _percentiles(
            durs,
            error_count=ev_errors[key],
            fallback_count=ev_fallbacks[key],
            skipped_count=ev_skipped[key],
        )
        for key, durs in sorted(ev_durations.items())
    }

    n = len(traces)
    if n == 0:
        return BaselineSnapshot(
            baseline_id=baseline_id,
            name=name,
            created_at=now_iso,
            environment=environment or "all",
            run_tag=run_tag or "",
            router_model=router_model or "",
            source=source,
            filters=filters,
            n_traces=0,
            n_spans=0,
            n_events=len(events),
            component_event_latencies=component_event_latencies,
            local_component_metrics=local_component_metrics or {},
            quality_metrics=quality_metrics or {},
        )

    walls = [float(t.wall_ms) for t in traces]
    sla_ms = float(traces[0].sla_ms or 2000.0)
    under_sla_pct = round(sum(1 for t in traces if t.under_sla) / n * 100.0, 2)

    error_traces = sum(1 for t in traces if any(not c.ok for c in t.calls))
    rates = {
        "blocked_pct": round(sum(1 for t in traces if t.blocked) / n * 100.0, 2),
        "abstained_pct": round(sum(1 for t in traces if t.abstained) / n * 100.0, 2),
        "verified_pct": round(sum(1 for t in traces if t.verified) / n * 100.0, 2),
        "escalated_pct": round(sum(1 for t in traces if t.escalated) / n * 100.0, 2),
        "hedged_pct": round(sum(1 for t in traces if t.hedged) / n * 100.0, 2),
        "skipped_clef_pct": round(sum(1 for t in traces if t.signals.skipped_clef) / n * 100.0, 2),
        "router_fallback_pct": round(sum(1 for t in traces if t.signals.fallback_used) / n * 100.0, 2),
        "error_pct": round(error_traces / n * 100.0, 2),
    }

    tot_equiv = sum(float(t.cost.total_equiv_usd) for t in traces)
    cost = {
        "total_equiv_usd": round(tot_equiv, 7),
        "mean_equiv_usd": round(tot_equiv / n, 7),
        "llm_usd": round(sum(float(t.cost.llm_usd) for t in traces), 7),
        "router_usd": round(sum(float(t.cost.router_usd) for t in traces), 7),
        "search_usd": round(sum(float(t.cost.search_usd) for t in traces), 7),
    }

    tot_tok = sum(int(t.total_tokens) for t in traces)
    tot_reason_tok = sum(int(t.reasoning_tokens) for t in traces)
    tot_retries_429 = sum(sum(int(c.retries_429) for c in t.calls) for t in traces)
    tokens = {
        "total_tokens": float(tot_tok),
        "mean_tokens": round(tot_tok / n, 2),
        "total_reasoning_tokens": float(tot_reason_tok),
        "mean_llm_calls": round(sum(int(t.llm_calls) for t in traces) / n, 3),
        "retries_429_total": float(tot_retries_429),
    }

    plan_dist = dict(Counter(t.plan.value for t in traces))
    band_dist = dict(Counter(t.band for t in traces))
    stop_dist = dict(Counter(t.stop_reason for t in traces))
    mode_dist = dict(Counter(t.input_mode.value for t in traces))

    cal_confs = sorted(float(t.confidence.calibrated) for t in traces)
    below_thresh = sum(1 for t in traces if t.confidence.calibrated < t.confidence.threshold)
    confidence = {
        "mean_calibrated": round(sum(cal_confs) / n, 4),
        "p50_calibrated": round(_nearest_rank(cal_confs, 0.50), 4),
        "p95_calibrated": round(_nearest_rank(cal_confs, 0.95), 4),
        "below_threshold_pct": round(below_thresh / n * 100.0, 2),
    }

    routed_traces = [t for t in traces if not t.signals.skipped_clef]
    decision_signals = {
        k: _signal_dist([float(getattr(t.signals, k)) for t in routed_traces])
        for k in _SIGNAL_KEYS
    }
    comp_choice_dist = dict(Counter(t.signals.complexity_choice for t in routed_traces))

    # Aggregate hierarchical spans
    span_durations: dict[str, list[float]] = defaultdict(list)
    span_errors: Counter[str] = Counter()
    span_fallbacks: Counter[str] = Counter()
    span_skipped: Counter[str] = Counter()
    total_spans = 0
    for t in traces:
        for sp in t.spans:
            total_spans += 1
            key = f"{sp.component}.{sp.operation}"
            span_durations[key].append(float(sp.duration_ms))
            if sp.status == "error":
                span_errors[key] += 1
            elif sp.status == "fallback":
                span_fallbacks[key] += 1
            elif sp.status == "skipped":
                span_skipped[key] += 1

    stage_latencies = {
        key: _percentiles(
            durs,
            error_count=span_errors[key],
            fallback_count=span_fallbacks[key],
            skipped_count=span_skipped[key],
        )
        for key, durs in sorted(span_durations.items())
    }

    # Aggregate per-model call telemetry
    model_buckets: dict[str, list[Any]] = defaultdict(list)
    for t in traces:
        for c in t.calls:
            model_buckets[f"{c.provider}:{c.model}"].append(c)

    model_stats: dict[str, dict[str, Any]] = {}
    for mkey, mcalls in sorted(model_buckets.items()):
        mc = len(mcalls)
        mwalls = sorted(float(c.wall_ms) for c in mcalls)
        mqueues = [float(c.queue_ms) for c in mcalls]
        mtoks = sum(int(c.prompt_tokens + c.completion_tokens) for c in mcalls)
        mretries = sum(int(c.retries_429) for c in mcalls)
        musd = sum(float(c.equiv_usd) for c in mcalls)
        model_stats[mkey] = {
            "calls": mc,
            "ok_rate": round(sum(1 for c in mcalls if c.ok) / mc, 4),
            "mean_ms": round(sum(mwalls) / mc, 2),
            "p95_ms": round(_nearest_rank(mwalls, 0.95), 2),
            "mean_queue_ms": round(sum(mqueues) / mc, 2),
            "total_tokens": mtoks,
            "retries_429": mretries,
            "total_usd": round(musd, 7),
        }

    detected_env = environment or (traces[0].environment if len({t.environment for t in traces}) == 1 else "mixed")
    detected_router = router_model or (
        next(iter({t.router_model for t in routed_traces if t.router_model}), "")
        if len({t.router_model for t in routed_traces if t.router_model}) == 1
        else ("mixed" if routed_traces else "")
    )

    return BaselineSnapshot(
        baseline_id=baseline_id,
        name=name,
        created_at=now_iso,
        environment=detected_env,
        run_tag=run_tag or "",
        router_model=detected_router,
        source=source,
        filters=filters,
        n_traces=n,
        n_spans=total_spans,
        n_events=len(events),
        sla_ms=sla_ms,
        under_sla_pct=under_sla_pct,
        wall_ms=_percentiles(walls),
        rates=rates,
        cost=cost,
        tokens=tokens,
        plan_distribution=plan_dist,
        band_distribution=band_dist,
        stop_reason_distribution=stop_dist,
        input_mode_distribution=mode_dist,
        confidence=confidence,
        decision_signals=decision_signals,
        complexity_choice_distribution=comp_choice_dist,
        stage_latencies=stage_latencies,
        component_event_latencies=component_event_latencies,
        model_stats=model_stats,
        local_component_metrics=local_component_metrics or {},
        quality_metrics=quality_metrics or {},
    )


def compare_baselines(
    base: BaselineSnapshot,
    candidate: BaselineSnapshot,
    *,
    p95_regression_pct: float = 15.0,
    sla_drop_pct: float = 3.0,
    accuracy_drop_pct: float = 2.0,
) -> BaselineDiff:
    """Compare a candidate BaselineSnapshot against a reference baseline and flag regressions."""
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    summary_deltas = {
        "wall_mean_ms": round(candidate.wall_ms.mean_ms - base.wall_ms.mean_ms, 2),
        "wall_p50_ms": round(candidate.wall_ms.p50_ms - base.wall_ms.p50_ms, 2),
        "wall_p95_ms": round(candidate.wall_ms.p95_ms - base.wall_ms.p95_ms, 2),
        "under_sla_pct": round(candidate.under_sla_pct - base.under_sla_pct, 2),
        "mean_equiv_usd": round(candidate.cost.get("mean_equiv_usd", 0.0) - base.cost.get("mean_equiv_usd", 0.0), 7),
        "mean_tokens": round(candidate.tokens.get("mean_tokens", 0.0) - base.tokens.get("mean_tokens", 0.0), 2),
        "error_pct": round(candidate.rates.get("error_pct", 0.0) - base.rates.get("error_pct", 0.0), 2),
        "router_fallback_pct": round(
            candidate.rates.get("router_fallback_pct", 0.0) - base.rates.get("router_fallback_pct", 0.0), 2
        ),
        "skipped_clef_pct": round(
            candidate.rates.get("skipped_clef_pct", 0.0) - base.rates.get("skipped_clef_pct", 0.0), 2
        ),
    }

    all_stages = sorted(set(base.stage_latencies) | set(candidate.stage_latencies))
    stage_deltas: dict[str, dict[str, float]] = {}
    for stage in all_stages:
        b = base.stage_latencies.get(stage)
        c = candidate.stage_latencies.get(stage)
        if b is None or c is None:
            continue
        stage_deltas[stage] = {
            "mean_ms": round(c.mean_ms - b.mean_ms, 2),
            "p95_ms": round(c.p95_ms - b.p95_ms, 2),
        }

    all_plans = sorted(set(base.plan_distribution) | set(candidate.plan_distribution))
    plan_shift_pct: dict[str, float] = {}
    bn = max(base.n_traces, 1)
    cn = max(candidate.n_traces, 1)
    for p in all_plans:
        b_pct = (base.plan_distribution.get(p, 0) / bn) * 100.0 if base.n_traces else 0.0
        c_pct = (candidate.plan_distribution.get(p, 0) / cn) * 100.0 if candidate.n_traces else 0.0
        plan_shift_pct[p] = round(c_pct - b_pct, 2)

    all_sigs = sorted(set(base.decision_signals) | set(candidate.decision_signals))
    signal_mean_deltas: dict[str, float] = {}
    for s in all_sigs:
        bs = base.decision_signals.get(s)
        cs = candidate.decision_signals.get(s)
        if bs is not None and cs is not None:
            signal_mean_deltas[s] = round(cs.mean - bs.mean, 4)

    quality_deltas: dict[str, float] = {}
    b_acc = base.quality_metrics.get("accuracy_pct")
    c_acc = candidate.quality_metrics.get("accuracy_pct")
    if isinstance(b_acc, (int, float)) and isinstance(c_acc, (int, float)):
        quality_deltas["accuracy_pct"] = round(float(c_acc) - float(b_acc), 2)

    regressions: list[str] = []
    improvements: list[str] = []

    if base.wall_ms.p95_ms > 0:
        pct_change = (candidate.wall_ms.p95_ms - base.wall_ms.p95_ms) / base.wall_ms.p95_ms * 100.0
        if pct_change > p95_regression_pct:
            regressions.append(
                f"p95_latency_regression: {base.wall_ms.p95_ms:.1f}ms -> {candidate.wall_ms.p95_ms:.1f}ms (+{pct_change:.1f}%)"
            )
        elif pct_change < -p95_regression_pct:
            improvements.append(
                f"p95_latency_improved: {base.wall_ms.p95_ms:.1f}ms -> {candidate.wall_ms.p95_ms:.1f}ms ({pct_change:.1f}%)"
            )

    sla_delta = summary_deltas["under_sla_pct"]
    if sla_delta < -sla_drop_pct:
        regressions.append(f"sla_drop: {base.under_sla_pct:.1f}% -> {candidate.under_sla_pct:.1f}% ({sla_delta:+.1f}%)")
    elif sla_delta > sla_drop_pct:
        improvements.append(f"sla_improved: {base.under_sla_pct:.1f}% -> {candidate.under_sla_pct:.1f}% ({sla_delta:+.1f}%)")

    acc_delta = quality_deltas.get("accuracy_pct")
    if acc_delta is not None:
        if acc_delta < -accuracy_drop_pct:
            regressions.append(f"accuracy_drop: {b_acc:.1f}% -> {c_acc:.1f}% ({acc_delta:+.1f}%)")
        elif acc_delta > accuracy_drop_pct:
            improvements.append(f"accuracy_improved: {b_acc:.1f}% -> {c_acc:.1f}% ({acc_delta:+.1f}%)")

    if summary_deltas["error_pct"] > 2.0:
        regressions.append(
            f"error_rate_increase: {base.rates.get('error_pct', 0.0):.1f}% -> {candidate.rates.get('error_pct', 0.0):.1f}%"
        )
    if summary_deltas["router_fallback_pct"] > 2.0:
        regressions.append(
            f"router_fallback_increase: {base.rates.get('router_fallback_pct', 0.0):.1f}% -> {candidate.rates.get('router_fallback_pct', 0.0):.1f}%"
        )

    return BaselineDiff(
        base_id=base.baseline_id,
        base_name=base.name,
        candidate_id=candidate.baseline_id,
        candidate_name=candidate.name,
        created_at=now_iso,
        summary_deltas=summary_deltas,
        stage_latency_deltas_ms=stage_deltas,
        plan_shift_pct=plan_shift_pct,
        signal_mean_deltas=signal_mean_deltas,
        quality_deltas=quality_deltas,
        regressions=regressions,
        improvements=improvements,
        passed=(len(regressions) == 0),
    )


def render_baseline_markdown(snap: BaselineSnapshot) -> str:
    """Render a BaselineSnapshot as a concise GitHub-flavored Markdown report."""
    lines: list[str] = [
        f"# KAIRO Baseline: `{snap.name}`",
        "",
        f"- **Baseline ID:** `{snap.baseline_id}`",
        f"- **Created:** `{snap.created_at}`",
        f"- **Environment:** `{snap.environment}` | **Run Tag:** `{snap.run_tag or '-'}` | **Router:** `{snap.router_model or '-'}`",
        f"- **Counts:** `{snap.n_traces}` traces · `{snap.n_spans}` spans · `{snap.n_events}` events",
        "",
        "## End-to-End Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Under {snap.sla_ms:.0f} ms SLA | {snap.under_sla_pct:.1f}% |",
        f"| Wall Mean / p50 / p95 / p99 | {snap.wall_ms.mean_ms:.1f} / {snap.wall_ms.p50_ms:.1f} / {snap.wall_ms.p95_ms:.1f} / {snap.wall_ms.p99_ms:.1f} ms |",
        f"| Wall Max | {snap.wall_ms.max_ms:.1f} ms |",
        f"| Mean / Total Equiv Cost | ${snap.cost.get('mean_equiv_usd', 0.0):.6f} / ${snap.cost.get('total_equiv_usd', 0.0):.6f} |",
        f"| Mean / Total Tokens | {snap.tokens.get('mean_tokens', 0.0):.1f} / {snap.tokens.get('total_tokens', 0.0):.0f} |",
        f"| Confidence Mean / p50 / Below Thresh | {snap.confidence.get('mean_calibrated', 0.0):.3f} / {snap.confidence.get('p50_calibrated', 0.0):.3f} / {snap.confidence.get('below_threshold_pct', 0.0):.1f}% |",
    ]
    if snap.quality_metrics and "accuracy_pct" in snap.quality_metrics:
        lines.append(f"| Accuracy (labeled suite) | **{snap.quality_metrics['accuracy_pct']}%** |")

    if snap.rates:
        lines.extend(["", "## Routing & Operational Rates", "", "| Rate | % |", "|---|---|"])
        for k, v in snap.rates.items():
            lines.append(f"| `{k}` | {v:.2f}% |")

    if snap.plan_distribution:
        lines.extend(["", "## Plan Distribution", "", "| Plan | Count | Share |", "|---|---|---|"])
        for plan, cnt in sorted(snap.plan_distribution.items(), key=lambda x: -x[1]):
            pct = (cnt / max(snap.n_traces, 1)) * 100.0
            lines.append(f"| `{plan}` | {cnt} | {pct:.1f}% |")

    if snap.decision_signals:
        lines.extend(
            [
                "",
                "## Stage-1 Decision Signal Distributions (non-bypassed)",
                "",
                "| Signal | N | Mean | p50 | p95 | >=0.5 Rate |",
                "|---|---|---|---|---|---|",
            ]
        )
        for sig, d in snap.decision_signals.items():
            lines.append(f"| `{sig}` | {d.n} | {d.mean:.4f} | {d.p50:.4f} | {d.p95:.4f} | {d.above_half_rate:.2%} |")

    if snap.stage_latencies:
        lines.extend(
            [
                "",
                "## Stage Latencies (from spans)",
                "",
                "| Stage (`component.operation`) | N | Mean ms | p50 ms | p95 ms | Max ms | Err | Fb | Skip |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for stage, st in snap.stage_latencies.items():
            lines.append(
                f"| `{stage}` | {st.n} | {st.mean_ms:.1f} | {st.p50_ms:.1f} | {st.p95_ms:.1f} | "
                f"{st.max_ms:.1f} | {st.error_count} | {st.fallback_count} | {st.skipped_count} |"
            )

    if snap.model_stats:
        lines.extend(
            [
                "",
                "## Per-Model Call Telemetry",
                "",
                "| Provider:Model | Calls | OK Rate | Mean ms | p95 ms | Queue ms | Tokens | 429s | Equiv USD |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for mk, ms in snap.model_stats.items():
            lines.append(
                f"| `{mk}` | {ms['calls']} | {ms['ok_rate']:.1%} | {ms['mean_ms']:.1f} | {ms['p95_ms']:.1f} | "
                f"{ms['mean_queue_ms']:.1f} | {ms['total_tokens']} | {ms['retries_429']} | ${ms['total_usd']:.6f} |"
            )

    if snap.local_component_metrics:
        lines.extend(["", "## Local Component Metrics", ""])
        for comp, data in snap.local_component_metrics.items():
            lines.append(f"### `{comp}`")
            lines.append(f"```json\n{__import__('json').dumps(data, indent=2)}\n```")

    if snap.component_event_latencies:
        lines.extend(
            [
                "",
                "## Component Event Latencies",
                "",
                "| Event (`component.operation`) | N | Mean ms | p50 ms | p95 ms | Err | Fb | Skip |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for ev_key, st in snap.component_event_latencies.items():
            lines.append(
                f"| `{ev_key}` | {st.n} | {st.mean_ms:.1f} | {st.p50_ms:.1f} | {st.p95_ms:.1f} | "
                f"{st.error_count} | {st.fallback_count} | {st.skipped_count} |"
            )

    return "\n".join(lines) + "\n"


def render_diff_markdown(diff: BaselineDiff) -> str:
    """Render a BaselineDiff as a concise Markdown comparison."""
    status = "PASS (no regressions)" if diff.passed else "FAIL (regressions detected)"
    lines = [
        f"# KAIRO Baseline Diff: `{diff.base_name}` → `{diff.candidate_name}`",
        "",
        f"- **Status:** **{status}**",
        f"- **Base ID:** `{diff.base_id}` | **Candidate ID:** `{diff.candidate_id}`",
        "",
        "## Summary Deltas (`candidate - base`)",
        "",
        "| Metric | Delta |",
        "|---|---|",
    ]
    for k, v in diff.summary_deltas.items():
        lines.append(f"| `{k}` | `{v:+}` |")
    for k, v in diff.quality_deltas.items():
        lines.append(f"| `quality.{k}` | `{v:+}` |")

    if diff.regressions:
        lines.extend(["", "## Regressions", ""])
        for r in diff.regressions:
            lines.append(f"- {r}")
    if diff.improvements:
        lines.extend(["", "## Improvements", ""])
        for im in diff.improvements:
            lines.append(f"- {im}")
    if diff.stage_latency_deltas_ms:
        lines.extend(["", "## Stage Latency Deltas (ms)", "", "| Stage | Δ Mean ms | Δ p95 ms |", "|---|---|---|"])
        for st, d in diff.stage_latency_deltas_ms.items():
            lines.append(f"| `{st}` | `{d['mean_ms']:+.2f}` | `{d['p95_ms']:+.2f}` |")
    if diff.signal_mean_deltas:
        lines.extend(["", "## Decision Signal Mean Deltas", "", "| Signal | Δ Mean |", "|---|---|"])
        for s, d in diff.signal_mean_deltas.items():
            lines.append(f"| `{s}` | `{d:+.4f}` |")
    return "\n".join(lines) + "\n"
