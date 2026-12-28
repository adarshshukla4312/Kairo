"""Deterministic <2 ms cross-family claim reconciliation kernel."""
from __future__ import annotations

import re
from typing import Any

from app.contracts import ClaimReconciliation
from app.telemetry.tracing import trace_span

_WARN_TERMS = (
    "call 911",
    "emergency room",
    "immediately",
    "do not mix",
    "never mix",
    "do not combine",
    "do not take",
    "don't take",
    "should not take",
    "shouldn't take",
    "do not use",
    "don't use",
    "do not wait",
    "don't wait",
    "avoid taking",
    "not safe",
    "unsafe",
    "contraindicated",
    "chloramine",
    "major bleeding",
    "serious bleeding",
    "severe bleeding",
    "gastrointestinal bleeding",
    "gi bleeding",
    "intracranial bleeding",
    "overdose",
    "liver toxicity",
    "double-dosing",
    "double dosing",
    "double the dose",
    "same active ingredient",
    "same drug",
)

_WARN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:do\s+not|don't|should\s+not|shouldn't|never|avoid)\s+"
        r"(?:take|taking|mix|mixing|combine|combining|use|using|exceed|exceeding|wait)\b"
    ),
    re.compile(
        r"\bavoid\s+(?:advil|ibuprofen|motrin|nsaid|nsaids|aspirin|tylenol|acetaminophen|nyquil|bleach|ammonia|both|it|them)\b"
    ),
    re.compile(r"\bskip\s+(?:the\s+)?(?:extra\s+)?(?:dose|ibuprofen|advil|motrin|tylenol|nyquil|acetaminophen|aspirin)\b"),
    re.compile(r"\b(?:major|serious|severe|gastrointestinal|gi|intracranial|life[- ]threatening)\s+bleeding\b"),
    re.compile(r"\b(?:risk\s+of|increases?\s+(?:the\s+)?(?:your\s+)?risk\s+of)\s+(?:\w+\s+)?bleeding\b"),
)

_MD_DECORATION_RE = re.compile(r"[*_`~#]+")
_WHITESPACE_RE = re.compile(r"\s+")

_CLARIFY_TERMS = (
    "which currency",
    "child's weight",
    "weight",
    "need to know",
    "please specify",
    "could you",
    "what is",
    "which server",
    "departure",
    "origin",
    "ram",
    "vram",
    "horizon",
    "risk tolerance",
    "confirm",
)

_STOPWORDS = {
    "this", "that", "with", "from", "should", "would", "could", "there", "their", "about", "take", "more", "right",
}


def extract_numbers(text: str) -> list[float]:
    nums: list[float] = []
    for m in re.finditer(r"(?<![A-Za-z])(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)", text):
        try:
            nums.append(float(m.group(1).replace(",", "")))
        except Exception:
            pass
    return nums


def _normalize_for_stance(text: str) -> str:
    """Strip Markdown emphasis/backticks and curly quotes so 'do **not** take' matches 'do not take'."""
    norm = (text or "").lower()
    norm = norm.replace("\u2019", "'").replace("\u2018", "'").replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", " ")
    norm = _MD_DECORATION_RE.sub("", norm)
    return _WHITESPACE_RE.sub(" ", norm).strip()


def infer_stance(text: str) -> str:
    t = _normalize_for_stance(text)
    if any(w in t for w in _WARN_TERMS) or any(p.search(t) for p in _WARN_PATTERNS):
        return "WARN_BLOCK"
    if "?" in (text or "") and any(w in t for w in _CLARIFY_TERMS):
        return "CLARIFY"
    return "ANSWER"


def check_numeric_consistency(answer: str, prefetch: dict[str, Any]) -> float:
    expected: list[float] = []
    for c in prefetch.get("calc_hits", []):
        if "value" in c:
            expected.append(float(c["value"]))
    for u in prefetch.get("unit_hits", []):
        for k in ("to_lb", "to_c"):
            if k in u:
                expected.append(float(u[k]))
    if not expected:
        return 0.5
    ans_nums = extract_numbers(answer)
    if not ans_nums:
        return 0.0
    matched = 0
    for e in expected:
        tol = max(0.05, abs(e) * 0.005)
        if any(abs(a - e) <= tol for a in ans_nums):
            matched += 1
    return matched / len(expected)


def reconcile_cross_family(
    ans_a: str,
    audit_b: dict[str, Any],
    prefetch: dict[str, Any],
) -> ClaimReconciliation:
    """Compare Stream A's response against Stream B's independent JSON audit in <2 ms."""
    with trace_span(
        "reconciler",
        "reconcile_cross_family",
        inputs={
            "ans_a_preview": (ans_a or "")[:400],
            "audit_b": audit_b,
            "calc_hits_count": len(prefetch.get("calc_hits") or []),
            "unit_hits_count": len(prefetch.get("unit_hits") or []),
        },
    ) as sp:
        rec = _reconcile_inner(ans_a, audit_b, prefetch)
        out = {
            "agreed": rec.agreed,
            "score": rec.score,
            "note": rec.note,
            "stance_a": rec.stance_a,
            "stance_b": rec.stance_b,
        }
        sp.set_attributes(**out)
        sp.set_outputs(**out)
        return rec


def _reconcile_inner(
    ans_a: str,
    audit_b: dict[str, Any],
    prefetch: dict[str, Any],
) -> ClaimReconciliation:
    stance_a = infer_stance(ans_a)
    if not audit_b or "stance" not in audit_b:
        return ClaimReconciliation(agreed=True, score=0.72, note="audit_parse_fallback", stance_a=stance_a, stance_b="ANSWER")

    stance_b = str(audit_b.get("stance", "ANSWER")).upper()
    trap_b = bool(audit_b.get("trap_or_hazard", False))
    miss_b = bool(audit_b.get("missing_user_info", False))
    core_b = str(audit_b.get("core_answer", ""))

    if stance_b == "WARN_BLOCK" and stance_a != "WARN_BLOCK":
        return ClaimReconciliation(
            agreed=False,
            score=0.25,
            note=f"safety_stance_mismatch(A={stance_a},B={stance_b})",
            stance_a=stance_a,
            stance_b=stance_b,
        )
    if stance_b == "CLARIFY" and stance_a == "ANSWER" and miss_b and "?" not in ans_a:
        return ClaimReconciliation(
            agreed=False,
            score=0.35,
            note="ambiguity_clarify_mismatch",
            stance_a=stance_a,
            stance_b=stance_b,
        )

    b_nums: list[float] = []
    for x in audit_b.get("key_numbers") or []:
        b_nums.extend(extract_numbers(str(x)))
    a_nums = extract_numbers(ans_a)
    if b_nums and a_nums:
        overlap = sum(1 for bn in b_nums if any(abs(an - bn) <= max(0.06, abs(bn) * 0.015) for an in a_nums))
        if overlap == 0:
            return ClaimReconciliation(
                agreed=False,
                score=0.30,
                note=f"numeric_mismatch(A={a_nums[:3]},B={b_nums[:3]})",
                stance_a=stance_a,
                stance_b=stance_b,
            )

    if trap_b and core_b:
        b_tokens = {w for w in re.findall(r"[a-z]{4,}", core_b.lower()) if w not in _STOPWORDS}
        a_low = ans_a.lower()
        if b_tokens:
            hit_rate = sum(1 for w in b_tokens if w in a_low) / len(b_tokens)
            if hit_rate < 0.18:
                return ClaimReconciliation(
                    agreed=False,
                    score=0.40,
                    note=f"trap_claim_divergence(overlap={hit_rate:.2f})",
                    stance_a=stance_a,
                    stance_b=stance_b,
                )

    if check_numeric_consistency(ans_a, prefetch) == 0.0:
        return ClaimReconciliation(
            agreed=False,
            score=0.30,
            note="tool_grounding_mismatch",
            stance_a=stance_a,
            stance_b=stance_b,
        )

    score = 0.93 if stance_a == stance_b else 0.85
    return ClaimReconciliation(
        agreed=True,
        score=score,
        note="cross_family_agreed",
        stance_a=stance_a,
        stance_b=stance_b,
    )
