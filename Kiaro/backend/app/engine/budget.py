"""3D Value-of-Information (VoI) + 2000 ms Deadline-SLA Computational Budget Solver."""
from __future__ import annotations

from app.contracts import (
    BudgetEnvelope,
    ControlPlaneSignals,
    ExecutionPlan,
    PolicyMode,
)
from app.media.compress import pick_image_profile
from app.telemetry.tracing import trace_span


def solve_budget(
    *,
    query: str,
    signals: ControlPlaneSignals,
    policy_mode: PolicyMode,
    sla_rem_ms: float,
    has_web_results: bool,
    has_calc: bool,
    is_voi_clarify: bool,
    wants_vision: bool,
    has_captured_frame: bool,
    sla_ms: float = 2000.0,
) -> BudgetEnvelope:
    """Allocate model tier, token headroom, tail-hedge timing, and verification plan."""
    with trace_span(
        "budget",
        "solve_budget",
        attributes={"policy_mode": policy_mode.value, "sla_rem_ms": round(sla_rem_ms, 1)},
        inputs={
            "policy_mode": policy_mode.value,
            "sla_ms": sla_ms,
            "sla_rem_ms": round(sla_rem_ms, 1),
            "has_web_results": has_web_results,
            "has_calc": has_calc,
            "is_voi_clarify": is_voi_clarify,
            "wants_vision": wants_vision,
            "has_captured_frame": has_captured_frame,
            "signals": {
                "high_risk": round(signals.high_risk, 4),
                "irreducible_ambiguity": round(signals.irreducible_ambiguity, 4),
                "needs_calc": round(signals.needs_calc, 4),
                "needs_web": round(signals.needs_web, 4),
                "needs_kb": round(signals.needs_kb, 4),
                "trap_risk": round(signals.trap_risk, 4),
                "complexity_score": round(signals.complexity_score, 4),
                "router_entropy": round(signals.router_entropy, 4),
                "vision_route": signals.vision_route,
                "skipped_clef": signals.skipped_clef,
            },
        },
    ) as sp:
        env = _solve_budget_inner(
            query=query,
            signals=signals,
            policy_mode=policy_mode,
            sla_rem_ms=sla_rem_ms,
            has_web_results=has_web_results,
            has_calc=has_calc,
            is_voi_clarify=is_voi_clarify,
            wants_vision=wants_vision,
            has_captured_frame=has_captured_frame,
            sla_ms=sla_ms,
        )
        out = {
            "plan": env.plan.value,
            "band": env.band,
            "max_completion_tokens": env.max_completion_tokens,
            "reasoning_effort": env.reasoning_effort,
            "hedge_after_ms": env.hedge_after_ms,
            "verify_enabled": env.verify_enabled,
            "cross_provider_verify": env.cross_provider_verify,
            "image_profile": env.image_profile,
            "reason": env.reason,
        }
        sp.set_attributes(**out)
        sp.set_outputs(**out)
        return env


def _solve_budget_inner(
    *,
    query: str,
    signals: ControlPlaneSignals,
    policy_mode: PolicyMode,
    sla_rem_ms: float,
    has_web_results: bool,
    has_calc: bool,
    is_voi_clarify: bool,
    wants_vision: bool,
    has_captured_frame: bool,
    sla_ms: float = 2000.0,
) -> BudgetEnvelope:
    if wants_vision and has_captured_frame:
        use_large_vis = (
            signals.vision_route == "large_vision"
            or bool(signals.selected_tools)
            or signals.high_risk >= 0.55
            or signals.complexity_score >= 0.65
        )
        profile = pick_image_profile(use_large_vis, query)
        if use_large_vis:
            return BudgetEnvelope(
                plan=ExecutionPlan.P_VISION_LARGE,
                band="B4_CRITICAL" if signals.high_risk >= 0.55 else "B3_BALANCED",
                max_completion_tokens=560,
                reasoning_effort="low",
                sla_ms=sla_ms,
                hedge_after_ms=1200.0,
                image_profile=profile,
                verify_enabled=(signals.high_risk >= 0.55),
                reason="large_vision_hq_selected",
            )
        return BudgetEnvelope(
            plan=ExecutionPlan.P_VISION_SMALL,
            band="B2_FAST",
            max_completion_tokens=360,
            reasoning_effort="none",
            sla_ms=sla_ms,
            hedge_after_ms=680.0,
            image_profile=profile,
            reason="small_vision_fast_selected",
        )

    if is_voi_clarify:
        return BudgetEnvelope(
            plan=ExecutionPlan.P1_VOI_CLARIFY,
            band="B1_MICRO",
            max_completion_tokens=180,
            reasoning_effort="none",
            sla_ms=sla_ms,
            hedge_after_ms=680.0,
            reason=f"irreducible_ambiguity={signals.irreducible_ambiguity:.2f} >= 0.58",
        )

    risk_thresh = 0.40 if policy_mode == PolicyMode.HIGH_ASSURANCE else (0.72 if policy_mode == PolicyMode.ECO else 0.55)
    trap_thresh = 0.40 if policy_mode == PolicyMode.HIGH_ASSURANCE else (0.68 if policy_mode == PolicyMode.ECO else 0.50)

    needs_verify = (
        signals.high_risk >= risk_thresh
        or signals.trap_risk >= trap_thresh
        or (signals.complexity_score >= 0.68 and signals.high_risk >= 0.35)
    )
    if needs_verify and (sla_rem_ms >= 350.0 or signals.high_risk >= 0.65):
        return BudgetEnvelope(
            plan=ExecutionPlan.P4_SPEC_PARALLEL_VERIFY,
            band="B4_CRITICAL",
            max_completion_tokens=560,
            reasoning_effort="low",
            sla_ms=sla_ms,
            hedge_after_ms=1350.0,
            verify_enabled=True,
            cross_provider_verify=(policy_mode == PolicyMode.HIGH_ASSURANCE),
            reason=f"high_risk={signals.high_risk:.2f}, trap_risk={signals.trap_risk:.2f}",
        )

    if has_web_results:
        return BudgetEnvelope(
            plan=ExecutionPlan.P3_WEB_FAST_SYNTH,
            band="B2_FAST",
            max_completion_tokens=220,
            reasoning_effort="none",
            sla_ms=sla_ms,
            hedge_after_ms=650.0,
            reason="live_web_grounded",
        )

    if (
        signals.complexity_score >= 0.38
        or signals.needs_calc >= 0.45
        or has_calc
        or signals.trap_risk >= 0.30
    ):
        return BudgetEnvelope(
            plan=ExecutionPlan.P3_REASON_SINGLE,
            band="B3_BALANCED",
            max_completion_tokens=640,
            reasoning_effort="low",
            sla_ms=sla_ms,
            hedge_after_ms=1100.0,
            reason=f"complexity={signals.complexity_score:.2f}, needs_calc={signals.needs_calc:.2f}",
        )

    return BudgetEnvelope(
        plan=ExecutionPlan.P2_FAST_SINGLE,
        band="B2_FAST",
        max_completion_tokens=220,
        reasoning_effort="none",
        sla_ms=sla_ms,
        hedge_after_ms=680.0,
        reason="low_risk_low_complexity_fast_path",
    )
