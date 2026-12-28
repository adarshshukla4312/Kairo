"""Vertical-slice tests for deterministic local tools, KB, media compression, and provider hub."""
from __future__ import annotations

import io
import time

from app.media.compress import (
    classify_image_prep,
    clear_vlm_cache_for_tests,
    compress_image_for_vlm,
    pick_image_profile,
)
from app.media.store import MediaStore
from app.providers.hub import EWMALatencyLedger, sanitize_groq_payload
from app.telemetry.tracing import RunSpanRecorder, ctx_span_recorder
from app.tools.local_tools import convert_units, safe_eval_expr, search_local_kb, speculative_local_prefetch
from PIL import Image, ImageDraw


def _make_test_image(width: int = 1600, height: int = 1200) -> bytes:
    img = Image.new("RGB", (width, height), color=(24, 64, 180))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_text_doc_image(width: int = 1280, height: int = 960, *, fmt: str = "PNG") -> bytes:
    """Synthetic high-contrast dense-text page triggering C2_TALL_OCR / C3_DENSE_OCR."""
    img = Image.new("RGB", (width, height), color=(250, 250, 250))
    draw = ImageDraw.Draw(img)
    for y in range(24, height - 24, 20):
        for x in range(24, width - 24, 18):
            draw.rectangle([x, y, x + 8, y + 10], fill=(15, 15, 15))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_flat_ui_image(width: int = 1920, height: int = 1080) -> bytes:
    """Synthetic crisp flat UI wireframe triggering C4_FLAT_UI (flat >= 0.80, top8 >= 0.82, crop_lap >= 300)."""
    img = Image.new("RGB", (width, height), color=(245, 247, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, width - 40, 120], fill=(30, 58, 138))
    # Two clean side-by-side panels with crisp vertical borders right inside the center 256x256 crop.
    cx = width // 2
    draw.rectangle([120, 180, cx - 20, height - 120], outline=(17, 24, 39), width=4, fill=(255, 255, 255))
    draw.rectangle([cx + 20, 180, width - 120, height - 120], outline=(17, 24, 39), width=4, fill=(255, 255, 255))
    draw.rectangle([160, 220, cx - 60, 265], fill=(59, 130, 246))
    draw.rectangle([cx + 60, 220, width - 160, 265], fill=(59, 130, 246))
    # Clean horizontal divider bar across the center for sharp Laplacian response.
    cy = height // 2
    draw.line([(cx - 100, cy), (cx + 100, cy)], fill=(15, 23, 42), width=3)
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
    clear_vlm_cache_for_tests()
    raw = _make_test_image(1600, 1200)
    assert pick_image_profile(False, "What color is this?") == "small_vision_fast"
    assert pick_image_profile(False, "Read the dosage label on this bottle") == "small_vision_text"
    assert pick_image_profile(True, "Analyze this circuit diagram") == "large_vision_hq"

    # C5_SCENE_FAST: simple scene on small_vision_fast -> 512px JPEG 4:2:0 (never AVIF)
    uri_small, meta_small = compress_image_for_vlm(raw, "small_vision_fast")
    assert uri_small.startswith("data:image/jpeg;base64,")
    assert not uri_small.startswith("data:image/avif")
    assert max(meta_small["sent_w"], meta_small["sent_h"]) <= 512

    # C0_PASSTHROUGH: already-compact WebP within max_edge passes through without re-encode
    small_webp_buf = io.BytesIO()
    Image.new("RGB", (640, 480), color=(40, 120, 200)).save(small_webp_buf, format="WEBP", quality=78, method=1)
    small_webp = small_webp_buf.getvalue()
    recorder = RunSpanRecorder(trace_id="tr_pass")
    tok = ctx_span_recorder.set(recorder)
    try:
        uri_pass, meta_pass = compress_image_for_vlm(small_webp, "large_vision_hq")
    finally:
        ctx_span_recorder.reset(tok)
    assert uri_pass.startswith("data:image/webp;base64,")
    assert meta_pass["sent_kb"] <= meta_pass["raw_kb"]
    assert meta_pass["sent_w"] == 640 and meta_pass["sent_h"] == 480
    pass_span = recorder.spans()[-1]
    assert pass_span.attributes["prep_class"] == "C0_PASSTHROUGH"
    assert pass_span.attributes["passthrough"] is True
    assert pass_span.attributes["cache_hit"] is False
    for key in ("prep_class", "codec", "quality", "method", "resize_filter", "feature_ms", "encode_ms", "passthrough", "cache_hit", "saved_kb"):
        assert key in pass_span.attributes

    # Compact JPEG <= 48 KB also passes through on small_vision_fast (0 full decode)
    small_jpg_buf = io.BytesIO()
    Image.new("RGB", (500, 375), color=(30, 90, 160)).save(small_jpg_buf, format="JPEG", quality=76)
    small_jpg = small_jpg_buf.getvalue()
    dec_jpg = classify_image_prep(small_jpg, "small_vision_fast", "What color is this?")
    assert dec_jpg.prep_class == "C0_PASSTHROUGH"
    assert dec_jpg.passthrough is True
    assert dec_jpg.codec == "jpeg"

    # Large PNG for large_vision_hq stays <= 1024px and stays WebP (never AVIF)
    hq_uri, hq_meta = compress_image_for_vlm(raw, "large_vision_hq")
    assert hq_uri.startswith("data:image/webp;base64,")
    assert not hq_uri.startswith("data:image/avif")
    assert max(hq_meta["sent_w"], hq_meta["sent_h"]) <= 1024
    assert hq_meta["sent_kb"] <= hq_meta["raw_kb"]

    store = MediaStore(ttl_seconds=0.05)
    media_id = store.put(raw)
    assert store.get(media_id) == raw
    time.sleep(0.08)
    assert store.get(media_id) is None


def test_adaptive_image_prep_classes_and_no_avif() -> None:
    clear_vlm_cache_for_tests()

    # C1_CRITICAL_DETAIL: soft image + explicit_hq or imprint_medical cue -> WebP
    soft_raw = _make_test_image(1600, 1200)
    dec_hq = classify_image_prep(soft_raw, "large_vision_hq", "Zoom in high resolution on this blurry pill")
    assert dec_hq.prep_class == "C1_CRITICAL_DETAIL"
    assert dec_hq.codec == "webp"
    assert dec_hq.max_edge == 1280
    assert dec_hq.resize_filter == "lanczos"

    uri_c1, _ = compress_image_for_vlm(
        soft_raw,
        "large_vision_hq",
        query_text="Check the pill imprint and dosage mg",
    )
    assert uri_c1.startswith("data:image/webp;base64,")

    # C2_TALL_OCR: 1080x1920 receipt keeps >= 768 short edge (768x1365) as WebP
    tall_raw = _make_text_doc_image(1080, 1920)
    dec_tall = classify_image_prep(tall_raw, "large_vision_hq", "Read this receipt")
    assert dec_tall.prep_class == "C2_TALL_OCR"
    assert dec_tall.codec == "webp"
    uri_tall, meta_tall = compress_image_for_vlm(tall_raw, "large_vision_hq", query_text="Read this receipt")
    assert uri_tall.startswith("data:image/webp;base64,")
    assert min(meta_tall["sent_w"], meta_tall["sent_h"]) >= 768
    assert max(meta_tall["sent_w"], meta_tall["sent_h"]) <= 1440

    # C3_DENSE_OCR: dense text 1280x960 -> <= 1024px WebP
    doc_raw = _make_text_doc_image(1280, 960)
    dec_doc = classify_image_prep(doc_raw, "small_vision_text", "Read the serial number")
    assert dec_doc.prep_class == "C3_DENSE_OCR"
    assert dec_doc.codec == "webp"
    uri_doc, meta_doc = compress_image_for_vlm(doc_raw, "small_vision_text", query_text="Read the serial number")
    assert uri_doc.startswith("data:image/webp;base64,")
    assert max(meta_doc["sent_w"], meta_doc["sent_h"]) <= 1024

    # C4_FLAT_UI: crisp flat diagram 1920x1080 -> <= 1024px WebP
    ui_raw = _make_flat_ui_image(1920, 1080)
    dec_ui = classify_image_prep(ui_raw, "small_vision_fast", "Explain this diagram")
    assert dec_ui.prep_class == "C4_FLAT_UI"
    assert dec_ui.codec == "webp"
    uri_ui, meta_ui = compress_image_for_vlm(ui_raw, "small_vision_fast", query_text="Explain this diagram")
    assert uri_ui.startswith("data:image/webp;base64,")
    assert max(meta_ui["sent_w"], meta_ui["sent_h"]) <= 1024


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
