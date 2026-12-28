"""Vertical-slice tests for deterministic local tools, KB, media compression, and provider hub."""
from __future__ import annotations

import io
import time

from app.media.compress import compress_image_for_vlm, pick_image_profile
from app.media.store import MediaStore
from app.providers.hub import EWMALatencyLedger, sanitize_groq_payload
from app.tools.local_tools import convert_units, safe_eval_expr, search_local_kb, speculative_local_prefetch
from PIL import Image


def _make_test_image(width: int = 1600, height: int = 1200) -> bytes:
    img = Image.new("RGB", (width, height), color=(24, 64, 180))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_safe_calculator_and_unit_converter() -> None:
    assert safe_eval_expr("(347 * 289) - (142 * 96)") == 86651.0
    assert safe_eval_expr("17^4 / 13") is not None
    assert safe_eval_expr("__import__('os').system('dir')") is None
    assert safe_eval_expr("(5)") is None
    assert safe_eval_expr("2**9999999") is None

    assert abs(convert_units(10.0, "kg", "lb") - 22.0462) < 0.01
    assert abs(convert_units(100.4, "f", "c") - 38.0) < 0.05
    assert abs(convert_units(750.0, "mg", "g") - 0.75) < 0.001


def test_local_kb_and_speculative_prefetch() -> None:
    hits_med = search_local_kb("Can I take Advil with ibuprofen for a headache?")
    assert any(h["id"] == "kb_ibuprofen" for h in hits_med)

    hits_ada = search_local_kb("What is the campus ADA CART captioning request deadline?")
    assert any(h["id"] == "kb_campus_ada" for h in hits_ada)

    hits_backup = search_local_kb("What are the PostgreSQL backup RPO and RTO targets?")
    assert any(h["id"] == "kb_db_backup_policy" for h in hits_backup)

    pre = speculative_local_prefetch("Compute (347 * 289) - (142 * 96) and convert 70 kg to lb")
    assert pre["calc_hits"][0]["value"] == 86651.0
    assert abs(pre["unit_hits"][0]["to_lb"] - 154.3236) < 0.01


def test_media_compression_and_ttl_store() -> None:
    raw = _make_test_image(1600, 1200)
    assert pick_image_profile(False, "What color is this?") == "small_vision_fast"
    assert pick_image_profile(False, "Read the dosage label on this bottle") == "small_vision_text"
    assert pick_image_profile(True, "Analyze this circuit diagram") == "large_vision_hq"

    uri_small, meta_small = compress_image_for_vlm(raw, "small_vision_fast")
    assert uri_small.startswith("data:image/webp;base64,")
    assert max(meta_small["sent_w"], meta_small["sent_h"]) <= 512

    # Already-compact WebP within max_edge passes through without double-transcode bloat
    small_webp_buf = io.BytesIO()
    Image.new("RGB", (640, 480), color=(40, 120, 200)).save(small_webp_buf, format="WEBP", quality=78, method=2)
    small_webp = small_webp_buf.getvalue()
    uri_pass, meta_pass = compress_image_for_vlm(small_webp, "large_vision_hq")
    assert uri_pass.startswith("data:image/webp;base64,")
    assert meta_pass["sent_kb"] <= meta_pass["raw_kb"]
    assert meta_pass["sent_w"] == 640 and meta_pass["sent_h"] == 480

    # Large WebP resized for large_vision_hq stays <= 1024px and stays WebP (never bloats into 4:4:4 JPEG)
    hq_uri, hq_meta = compress_image_for_vlm(raw, "large_vision_hq")
    assert hq_uri.startswith("data:image/webp;base64,")
    assert max(hq_meta["sent_w"], hq_meta["sent_h"]) <= 1024
    assert hq_meta["sent_kb"] <= hq_meta["raw_kb"]

    store = MediaStore(ttl_seconds=0.05)
    media_id = store.put(raw)
    assert store.get(media_id) == raw
    time.sleep(0.08)
    assert store.get(media_id) is None


def test_groq_payload_sanitization_and_ewma_ledger() -> None:
    dirty = {
        "model": "openai/gpt-oss-120b",
        "messages": [{"role": "user", "content": "hi", "name": "alice"}],
        "logprobs": True,
        "top_logprobs": 5,
        "logit_bias": {"123": 1.0},
        "max_completion_tokens": 560,
    }
    clean = sanitize_groq_payload(dirty)
    assert "logprobs" not in clean
    assert "top_logprobs" not in clean
    assert "logit_bias" not in clean
    assert "name" not in clean["messages"][0]
    assert clean["max_completion_tokens"] == 560

    ledger = EWMALatencyLedger()
    before = ledger.estimate_ms("qwen/qwen3.8-27b:none")
    ledger.update("qwen/qwen3.8-27b:none", wall_ms=400.0, queue_ms=100.0, completion_tokens=50, completion_ms=150.0)
    after = ledger.estimate_ms("qwen/qwen3.8-27b:none")
    assert after != before
