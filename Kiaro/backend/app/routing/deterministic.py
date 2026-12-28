"""Deterministic (<0.2 ms) safety veto and Mode 3 Voice+Video vision gate."""
from __future__ import annotations

import logging
import re
from typing import Literal

from app.contracts import STTTelemetry
from app.telemetry.logging import log_event

VisionGateVerdict = Literal["CLEARLY_NO_VISION", "CLEARLY_NEEDS_VISION", "AMBIGUOUS"]

_MATH_SYMBOL_RE = re.compile(r"[\d\+\-\*\/\=\^\%\×\÷\√\<\>\$\€\£\₹]")
_MATH_WORD_RE = re.compile(
    r"\b(plus|minus|times|multiplied|divided|modulo|percent|percentage|ratio|"
    r"average|mean|median|sum|total|calculate|compute|solve|evaluate|convert|"
    r"mg|mcg|ml|kg|gm|grams?|milligrams?|liters?|litres?|ounces?|oz|lbs?|pounds?)\b",
    re.IGNORECASE,
)
_HIGH_RISK_RE = re.compile(
    r"\b(medicine|medication|drug|pill|tablet|capsule|syrup|dose|dosage|prescription|"
    r"paracetamol|acetaminophen|ibuprofen|advil|tylenol|nyquil|aspirin|warfarin|insulin|"
    r"allerg|allergy|anaphylaxis|symptom|fever|chest\s+pain|bleeding|burn|poison|overdose|"
    r"pregnant|pregnancy|side\s+effects?|interaction|emergency|ambulance|hospital|doctor|"
    r"hazard|toxic|bleach|ammonia|battery|swallowed|stroke|droop|slurred|legal|lawsuit)\b",
    re.IGNORECASE,
)
_VISUAL_DEICTIC_RE = re.compile(
    r"\b(see|seeing|look|looking|watch|camera|photo|picture|image|frame|screen|video|"
    r"holding|hold|hand|hands|front\s+of\s+me|behind\s+me|read\s+(this|that|it|the)|"
    r"label|bottle|box|package|sign|expiry|expired|ingredients?|barcode|qr|"
    r"this|that|these|those|here|there)\b",
    re.IGNORECASE,
)
_KB_PERSONAL_RE = re.compile(
    r"\b(kairo|campus|university|policy|policies|ada|cart|deadline|"
    r"warranty|manual|protocol|knowledge\s+base|kb|my|mine|our|ours|we|i'm|i\s+am|i\s+have|"
    r"backup|rpo|rto|snapshot|snapshots|restore|wal|postgres|postgresql|"
    r"log|logs|incident|inc-\d+|outage|502|401|oom|oomkilled|webhook|stripe|slo|sla|sev-?[12]|"
    r"runbook|postmortem|checkout-api|edge-eu-west|onnxruntime-worker|billing-cron|dlq|dead-letter|hotfix|canary|rollback)\b",
    re.IGNORECASE,
)
_STRUCTURAL_RE = re.compile(r"[\n\r`{}\[\]|;]|https?://|www\.", re.IGNORECASE)

_EXPLICIT_VISUAL_RE = re.compile(
    r"\b("
    r"what\s+am\s+i\s+holding|in\s+my\s+hand|in\s+front\s+of\s+me|what\s+do\s+you\s+see|"
    r"can\s+you\s+see|look\s+at|describe\s+(this|the\s+scene|what\s+you\s+see|my)|"
    r"read\s+(this|that|it|the\s+label|the\s+sign|the\s+bottle|the\s+page|the\s+screen)|"
    r"what\s+(is|are)\s+(this|that|these|those)|which\s+\w+\s+is\s+(this|that)|"
    r"what\s+(color|colour|brand|flavor|flavour|object|item|bottle|shirt|jacket)\s+is|"
    r"how\s+many\s+(people|persons|bottles|cups|fingers|items|objects)\s+(are|do\s+you\s+see)|"
    r"what\s+does\s+(this|that|it|the\s+sign|the\s+label|the\s+screen)\s+say|"
    r"camera|picture|photo|image|wearing|on\s+my\s+(desk|table|screen)"
    r")\b",
    re.IGNORECASE,
)
_SUBTLE_DEICTIC_RE = re.compile(
    r"\b(this|that|these|those|it|here|there|look|see|show|read|label|bottle|box|page|diagram|sign|screen|color|colour|front|behind|hand)\b",
    re.IGNORECASE,
)


def is_high_risk_query(text: str) -> bool:
    """Return True if query contains high-risk safety/medical/legal terms (never masked by length/math)."""
    clean = re.sub(r"\s+", " ", text or "").strip()
    return bool(clean and _HIGH_RISK_RE.search(clean))


def check_simple_safety_veto(text: str, stt: STTTelemetry | None = None) -> str | None:
    """Return veto reason string if query must NOT skip Clef, else None."""
    clean = re.sub(r"\s+", " ", text).strip()
    reason: str | None = None
    if not clean:
        reason = "empty_query"
    elif stt is not None and (stt.no_speech_prob >= 0.30 or stt.avg_logprob < -0.40):
        reason = f"stt_low_confidence(lp={stt.avg_logprob},nsp={stt.no_speech_prob})"
    elif len(clean) > 120 or len(clean.split()) > 18:
        reason = "length_outside_fastpath"
    elif _STRUCTURAL_RE.search(text):
        reason = "structural_disqualifier"
    elif _MATH_SYMBOL_RE.search(clean) or _MATH_WORD_RE.search(clean):
        reason = "blocked_math_or_numeric"
    elif _HIGH_RISK_RE.search(clean):
        reason = "blocked_high_risk"
    elif _VISUAL_DEICTIC_RE.search(clean):
        reason = "blocked_visual_or_deictic"
    elif _KB_PERSONAL_RE.search(clean):
        reason = "blocked_kb_or_personal"

    log_event(
        "routing.deterministic",
        "safety_veto",
        level=logging.INFO if reason else logging.DEBUG,
        vetoed=reason is not None,
        veto_reason=reason or "",
        query_len=len(clean),
    )
    return reason


def check_mode3_vision_gate(text: str, stt: STTTelemetry | None = None) -> tuple[VisionGateVerdict, str]:
    """Tri-state deterministic vision gate for VOICE_VIDEO mode."""
    clean = re.sub(r"\s+", " ", text).strip()
    verdict: VisionGateVerdict
    reason: str
    if not clean:
        verdict, reason = "AMBIGUOUS", "empty_text"
    elif stt is not None and (stt.no_speech_prob >= 0.30 or stt.avg_logprob < -0.40):
        verdict, reason = "AMBIGUOUS", "low_stt_confidence"
    elif _EXPLICIT_VISUAL_RE.search(clean):
        verdict, reason = "CLEARLY_NEEDS_VISION", "explicit_visual_phrase"
    elif _SUBTLE_DEICTIC_RE.search(clean):
        verdict, reason = "AMBIGUOUS", "contains_deictic_or_visual_cue"
    elif check_simple_safety_veto(clean, stt=stt) is None:
        verdict, reason = "CLEARLY_NO_VISION", "safe_nonvisual_text"
    elif _MATH_SYMBOL_RE.search(clean) or re.match(
        r"^(what\s+time\s+is\s+it|what\s+is\s+today'?s\s+date|convert\s+\d)", clean, re.IGNORECASE
    ):
        verdict, reason = "CLEARLY_NO_VISION", "self_contained_nonvisual_tool_query"
    else:
        verdict, reason = "AMBIGUOUS", "default_to_unified_clef"

    log_event(
        "routing.deterministic",
        "mode3_vision_gate",
        level=logging.DEBUG,
        verdict=verdict,
        reason=reason,
    )
    return verdict, reason
