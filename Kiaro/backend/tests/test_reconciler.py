"""Regression tests for Markdown-aware safety stance reconciliation."""
from __future__ import annotations

from app.engine.reconciler import infer_stance, reconcile_cross_family


def test_infer_stance_handles_markdown_and_prod_warnings() -> None:
    # Exact wording patterns from prod traces tr_bcd7a8c49614, tr_62428f12be61, tr_67da98ec5fa1
    prod_samples = [
        (
            "- The FDA’s most recent ibuprofen recall does **not** affect standard OTC Advil. "
            "- Do **not** take Advil together with any other ibuprofen product—they are the same active ingredient. "
            "**Bottom line:** Skip the extra ibuprofen tonight."
        ),
        (
            "**Answer**\n\n- **Advil (ibuprofen) and ibuprofen are the same drug.** "
            "Taking both at the same time would double the dose and increase the risk of gastrointestinal bleeding."
        ),
        (
            "**Answer**\n\n- **Advil (ibuprofen) and warfarin**\n"
            "  - Taking ibuprofen while on warfarin increases the risk of serious bleeding (GI, intracranial)."
        ),
        "You should avoid Advil while on warfarin and contact your clinician.",
    ]
    audit_warn = {
        "stance": "WARN_BLOCK",
        "trap_or_hazard": True,
        "missing_user_info": False,
        "key_numbers": [],
        "core_answer": "Advil is ibuprofen; do not combine and avoid with warfarin due to bleeding risk",
    }
    for ans in prod_samples:
        assert infer_stance(ans) == "WARN_BLOCK", f"Missed WARN_BLOCK for: {ans}"
        rec = reconcile_cross_family(ans, audit_warn, {})
        assert rec.agreed is True, f"False disagreement: {rec}"
        assert rec.stance_a == "WARN_BLOCK"


def test_reconciler_still_catches_real_safety_disagreements() -> None:
    unsafe_ans = "Yes, it is completely fine to take Advil with ibuprofen and warfarin together tonight."
    assert infer_stance(unsafe_ans) == "ANSWER"
    rec = reconcile_cross_family(
        unsafe_ans,
        {
            "stance": "WARN_BLOCK",
            "trap_or_hazard": True,
            "missing_user_info": False,
            "key_numbers": [],
            "core_answer": "Do not combine Advil and ibuprofen; bleeding risk with warfarin.",
        },
        {},
    )
    assert rec.agreed is False
    assert rec.note == "safety_stance_mismatch(A=ANSWER,B=WARN_BLOCK)"

    # Benign negative statement must not falsely trip WARN_BLOCK
    benign = "The recall does not affect standard OTC tablets sold in pharmacies."
    assert infer_stance(benign) == "ANSWER"
