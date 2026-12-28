"""5-Fold CV Logistic Confidence Calibrator fitted on N=132 real KAIRO runs."""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Literal

from app.contracts import ConfidenceBreakdown
from app.telemetry.logging import log_event
from app.telemetry.tracing import trace_span

CALIB_BIAS = 2.0905
CALIB_WEIGHTS: dict[str, float] = {
    "truncated": -0.2607,
    "empty_ans": -0.2067,
    "irreducible_ambiguity": -0.1706,
    "complexity": -0.1344,
    "high_risk": +0.0973,
    "agree_pos": +0.0937,
    "reasoning_ratio": -0.0910,
    "router_entropy": -0.0883,
    "kb_grounded": +0.0804,
    "verified": +0.0792,
    "tool_match": +0.0490,
    "trap_risk": -0.0445,
    "web_grounded": -0.0186,
    "agree_neg": -0.0145,
}

_UNCERTAINTY_CUE_RE = re.compile(
    r"\b("
    r"i\s+(?:can't|cannot|couldn't)\s+(?:see|tell|determine|verify|identify|read)"
    r"|no\s+visible\s+objects?"
    r"|unable\s+to\s+(?:see|determine|verify|identify|answer|read)"
    r"|i(?:'m|\s+am)\s+not\s+sure"
    r"|not\s+enough\s+information"
    r"|unclear\s+from\s+the\s+image"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ConfidenceGateDecision:
    action: Literal["accept", "escalate", "abstain"]
    reason: str


def acceptance_threshold(high_risk: float) -> float:
    if high_risk >= 0.55:
        return 0.879
    if high_risk >= 0.30:
        return 0.850
    return 0.809


def calibrated_confidence(feats: dict[str, Any], answer: str) -> ConfidenceBreakdown:
    """Compute empirically calibrated P(correct | features) and 5-group UI factor scores."""
    cfa = feats.get("cross_family_agree", -1)
    call_ok = bool(feats.get("call_ok", True))
    clean_ans = (answer or "").strip()
    has_uncertainty = bool(_UNCERTAINTY_CUE_RE.search(clean_ans))

    vec = {
        "high_risk": float(feats.get("high_risk", 0.0)),
        "irreducible_ambiguity": float(feats.get("irreducible_ambiguity", 0.0)),
        "complexity": float(feats.get("complexity", 0.5)),
        "router_entropy": float(feats.get("router_entropy", 0.5)),
        "trap_risk": float(feats.get("trap_risk", 0.0)),
        "reasoning_ratio": float(feats.get("reasoning_ratio", 0.0)),
        "tool_match": float(feats.get("tool_match", 0.5)),
        "kb_grounded": float(feats.get("kb_grounded", 0)),
        "web_grounded": float(feats.get("web_grounded", 0)),
        "verified": float(feats.get("verified", 0)),
        "agree_pos": 1.0 if cfa == 1 else 0.0,
        "agree_neg": 1.0 if cfa == 0 else 0.0,
        "truncated": float(feats.get("truncated", 0)),
        "empty_ans": 1.0 if len(clean_ans) < 3 else 0.0,
    }
    contributions: dict[str, float] = {}
    z = CALIB_BIAS
    for k, w in CALIB_WEIGHTS.items():
        delta = w * vec[k]
        z += delta
        if abs(delta) >= 1e-4:
            contributions[k] = round(delta, 4)

    penalties: dict[str, float] = {}
    if not call_ok:
        z -= 1.20
        penalties["call_failed"] = -1.20
    if vec["empty_ans"] > 0:
        z -= 1.40
        penalties["empty_answer"] = -1.40
    if vec["truncated"] > 0:
        z -= 0.65
        penalties["truncated"] = -0.65
    if has_uncertainty:
        z -= 0.85
        penalties["uncertainty_language"] = -0.85
    if vec["tool_match"] == 0.0:
        z -= 0.75
        penalties["tool_mismatch"] = -0.75
    cal = round(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z)))), 4)

    raw = 0.88
    if not call_ok:
        raw -= 0.50
    if vec["truncated"] > 0:
        raw -= 0.35
    if vec["empty_ans"] > 0:
        raw -= 0.50
    if has_uncertainty:
        raw -= 0.30
    if vec["tool_match"] == 0.0:
        raw -= 0.25
    if cfa == 0:
        raw -= 0.25
    elif cfa == 1:
        raw += 0.05
    raw = round(max(0.05, min(0.99, raw)), 4)

    factors = {
        "s_tool": round(vec["tool_match"], 3),
        "s_grounding": round(min(1.0, 0.4 + 0.35 * vec["kb_grounded"] + 0.25 * vec["web_grounded"]), 3),
        "s_verifier": round(0.95 if cfa == 1 else (0.25 if cfa == 0 else (0.75 if vec["verified"] else 0.65)), 3),
        "s_router": round(max(0.0, 1.0 - 0.5 * vec["router_entropy"] - 0.3 * vec["irreducible_ambiguity"]), 3),
        "s_answer_quality": round(
            max(
                0.0,
                1.0
                - (0.5 if not call_ok else 0.0)
                - 0.5 * vec["truncated"]
                - 0.5 * vec["empty_ans"]
                - (0.35 if has_uncertainty else 0.0)
                - 0.25 * vec["reasoning_ratio"],
            ),
            3,
        ),
    }

    result = ConfidenceBreakdown(
        calibrated=cal,
        raw_heuristic=raw,
        threshold=acceptance_threshold(vec["high_risk"]),
        factors=factors,
        logit_z=round(z, 4),
        bias=CALIB_BIAS,
        contributions=contributions,
        penalties=penalties,
    )
    log_event(
        "confidence",
        "calibrated",
        level=logging.DEBUG,
        calibrated=result.calibrated,
        raw_heuristic=result.raw_heuristic,
        threshold=result.threshold,
        logit_z=result.logit_z,
        penalties=result.penalties,
    )
    return result


def evaluate_confidence_gate(
    conf: ConfidenceBreakdown,
    *,
    high_risk: float,
    call_ok: bool = True,
    answer: str = "",
    sla_rem_ms: float = 0.0,
    can_escalate: bool = False,
    min_escalate_sla_ms: float = 320.0,
    gate_stage: str = "confidence_gate",
) -> ConfidenceGateDecision:
    """Decide whether to accept, escalate, or safely abstain based on calibrated confidence."""
    op_name = gate_stage.strip() or "confidence_gate"
    in_payload = {
        "gate_stage": op_name,
        "calibrated": conf.calibrated,
        "raw_heuristic": conf.raw_heuristic,
        "threshold": conf.threshold,
        "logit_z": conf.logit_z,
        "factors": conf.factors,
        "contributions": conf.contributions,
        "penalties": conf.penalties,
        "high_risk": round(high_risk, 4),
        "call_ok": call_ok,
        "answer_len": len((answer or "").strip()),
        "can_escalate": can_escalate,
        "sla_rem_ms": round(sla_rem_ms, 1),
        "min_escalate_sla_ms": round(min_escalate_sla_ms, 1),
    }
    with trace_span(
        "confidence",
        op_name,
        attributes={
            "calibrated": conf.calibrated,
            "raw_heuristic": conf.raw_heuristic,
            "threshold": conf.threshold,
            "high_risk": round(high_risk, 4),
            "can_escalate": can_escalate,
            "sla_rem_ms": round(sla_rem_ms, 1),
        },
        inputs=in_payload,
    ) as sp:
        clean_ans = (answer or "").strip()
        if not call_ok or len(clean_ans) < 3:
            dec = (
                ConfidenceGateDecision(action="escalate", reason="call_failed_or_empty")
                if (can_escalate and sla_rem_ms >= min_escalate_sla_ms)
                else ConfidenceGateDecision(action="abstain", reason="call_failed_or_empty")
            )
        else:
            below_threshold = conf.calibrated < conf.threshold or conf.raw_heuristic < 0.45
            if not below_threshold:
                dec = ConfidenceGateDecision(action="accept", reason="ok")
            elif can_escalate and sla_rem_ms >= min_escalate_sla_ms:
                dec = ConfidenceGateDecision(action="escalate", reason="below_threshold")
            elif high_risk >= 0.55:
                dec = ConfidenceGateDecision(action="abstain", reason="high_risk_low_confidence")
            elif conf.calibrated < 0.55 or (conf.calibrated < conf.threshold - 0.12 and conf.raw_heuristic < 0.55):
                dec = ConfidenceGateDecision(action="abstain", reason="critically_low_confidence")
            else:
                dec = ConfidenceGateDecision(action="accept", reason="best_available_within_sla")
        sp.set_attributes(action=dec.action, reason=dec.reason)
        sp.set_outputs(action=dec.action, reason=dec.reason)
        return dec
