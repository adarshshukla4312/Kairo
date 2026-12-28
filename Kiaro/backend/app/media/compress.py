"""Adaptive image optimization for durable WebP archival and VLM inference."""
from __future__ import annotations

import base64
import hashlib
import io
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError, features

from app.contracts import ImageProfile
from app.telemetry.tracing import trace_span

DEFAULT_MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
_VLM_CACHE_MAX_ITEMS = 32
_HAS_WEBP = bool(features.check("webp"))

_EXPLICIT_HQ_RE = re.compile(
    r"\b(high[\s-]?(?:res|resolution|quality|detail)|full[\s-]?(?:res|resolution)|zoom\s+in|tiny\s+text|microscopic|blurry|unreadable|illegible|inspect\s+closely)\b",
    re.IGNORECASE,
)
_IMPRINT_MEDICAL_RE = re.compile(
    r"\b(pill|pills|tablet|capsule|imprint|dosage|dose|mg|ml|mcg|ndc|rx|prescription|medication|medicine|advil|ibuprofen|tylenol|acetaminophen|label|ingredients?|drug|pharmacy|warning)\b",
    re.IGNORECASE,
)
_OCR_DENSE_RE = re.compile(
    r"\b(read|text|written|receipt|invoice|bill|menu|expiry|expired|exp|lot|serial|fine\s+print|number|price|sign|barcode|qr|transcribe|ocr|document|form|letter|page)\b",
    re.IGNORECASE,
)
_DIAGRAM_CODE_RE = re.compile(
    r"\b(chart|diagram|graph|plot|screenshot|screen|code|ui|interface|equation|math|formula|circuit|schematic|table|slide|wireframe|error\s+message|stack\s*trace)\b",
    re.IGNORECASE,
)
_FINE_TEXT_CUE_RE = re.compile(
    r"\b(read|label|text|written|ingredients?|dosage|dose|mg|ml|mcg|ndc|rx|prescription|pill|imprint|expiry|expired|fine\s+print|code|equation|math|formula|number|price|menu|sign|receipt|invoice|serial|lot|chart|diagram|screenshot)\b",
    re.IGNORECASE,
)

PROFILE_SPECS: dict[ImageProfile, tuple[int, int]] = {
    "none": (0, 0),
    "small_vision_fast": (512, 76),
    "small_vision_text": (768, 76),
    "large_vision_hq": (1024, 78),
}
_PASSTHROUGH_MAX_BYTES = 48 * 1024
_WEBP_PASSTHROUGH_MAX_BYTES = _PASSTHROUGH_MAX_BYTES
_TALL_SHORT_EDGE_CAP = 768
_TALL_LONG_EDGE_CAP = 1440

_RESAMPLE_MAP = {
    "hamming": Image.Resampling.HAMMING,
    "bilinear": Image.Resampling.BILINEAR,
    "lanczos": Image.Resampling.LANCZOS,
}

_VLM_CACHE_LOCK = threading.Lock()
_VLM_CACHE: OrderedDict[tuple[str, str], tuple[str, dict[str, int]]] = OrderedDict()
_VLM_CACHE_META: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()


@dataclass(frozen=True, slots=True)
class PrepDecision:
    prep_class: str
    codec: str  # "webp" | "jpeg"
    max_edge: int
    quality: int
    method: int  # 0/1 for WebP, -1 for JPEG/passthrough
    resize_filter: str  # "none" | "hamming" | "bilinear" | "lanczos"
    subsampling: int = -1  # 2 (4:2:0) or 0 (4:4:4) for JPEG
    short_edge_cap: int = 0
    intent: str = "scene_simple"
    is_flat_ui: bool = False
    is_doc_text: bool = False
    is_soft_detail: bool = False
    is_tall_doc: bool = False
    edge_density: float = 0.0
    flat_ratio: float = 0.0
    top8_ratio: float = 0.0
    text_ratio: float = 0.0
    crop_lap: float = 0.0
    aspect_ratio: float = 1.0
    feature_ms: float = 0.0
    passthrough: bool = False


def clear_vlm_cache_for_tests() -> None:
    """Clear the in-memory VLM data-URI cache."""
    with _VLM_CACHE_LOCK:
        _VLM_CACHE.clear()
        _VLM_CACHE_META.clear()


def _store_vlm_cache(
    cache_key: tuple[str, str],
    data_uri: str,
    meta: dict[str, int],
    prep_meta: dict[str, Any],
) -> None:
    with _VLM_CACHE_LOCK:
        _VLM_CACHE[cache_key] = (data_uri, dict(meta))
        _VLM_CACHE.move_to_end(cache_key)
        _VLM_CACHE_META[cache_key] = dict(prep_meta)
        _VLM_CACHE_META.move_to_end(cache_key)
        while len(_VLM_CACHE) > _VLM_CACHE_MAX_ITEMS:
            evicted_key, _ = _VLM_CACHE.popitem(last=False)
            _VLM_CACHE_META.pop(evicted_key, None)


def _get_vlm_cache(
    cache_key: tuple[str, str],
) -> tuple[str, dict[str, int], dict[str, Any]] | None:
    with _VLM_CACHE_LOCK:
        cached = _VLM_CACHE.get(cache_key)
        if cached is None:
            return None
        _VLM_CACHE.move_to_end(cache_key)
        prep_meta = _VLM_CACHE_META.get(cache_key)
        if prep_meta is not None:
            _VLM_CACHE_META.move_to_end(cache_key)
        return cached[0], dict(cached[1]), dict(prep_meta or {})


def detect_image_content_type(raw_bytes: bytes) -> str:
    """Sniff MIME content type from leading magic bytes."""
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return "application/octet-stream"


def _detect_intent(query_text: str) -> str:
    text = query_text or ""
    if not text:
        return "scene_simple"
    if _EXPLICIT_HQ_RE.search(text):
        return "explicit_hq"
    if _IMPRINT_MEDICAL_RE.search(text):
        return "imprint_medical"
    if _OCR_DENSE_RE.search(text):
        return "ocr_dense"
    if _DIAGRAM_CODE_RE.search(text):
        return "diagram_code"
    return "scene_simple"


def pick_image_profile(is_large_vision: bool, query_text: str) -> ImageProfile:
    if is_large_vision:
        return "large_vision_hq"
    if _FINE_TEXT_CUE_RE.search(query_text):
        return "small_vision_text"
    return "small_vision_fast"


def _probe_header(raw_bytes: bytes) -> tuple[str, int, int] | None:
    """Header-only image probe (no full pixel decode)."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            fmt = (probe.format or "").upper()
            w, h = probe.size
        if w > 0 and h > 0:
            return fmt, w, h
    except Exception:
        return None
    return None


def _fast_features_from_rgb(img: Image.Image) -> dict[str, float]:
    """Compute BILINEAR-160 + center-256 Laplacian features on an already-decoded RGB image."""
    w, h = img.size
    ar = max(w / max(h, 1), h / max(w, 1))

    # Anti-aliased BILINEAR-160 thumbnail prevents aliasing spikes on noisy/foliage photos.
    thumb = img.copy()
    thumb.thumbnail((160, 160), Image.Resampling.BILINEAR)
    arr = np.asarray(thumb, dtype=np.int32)
    gray = (arr[:, :, 0] * 77 + arr[:, :, 1] * 150 + arr[:, :, 2] * 29) >> 8

    if gray.shape[0] >= 2 and gray.shape[1] >= 2:
        dx = np.abs(gray[:-1, 1:] - gray[:-1, :-1])
        dy = np.abs(gray[1:, :-1] - gray[:-1, :-1])
        grad = dx + dy
        edge_density = float(np.mean(grad >= 28))
        flat_ratio = float(np.mean(grad < 6))
        # High-contrast fine stroke proxy on luminance transitions.
        text_ratio = float(np.mean((grad >= 45) & (gray[:-1, :-1] > 140)))
    else:
        edge_density = 0.0
        flat_ratio = 1.0
        text_ratio = 0.0

    # Top-8 color bucket concentration (quantized 3 bits/channel = 512 bins).
    q = arr >> 5
    idx = (q[:, :, 0] << 6) | (q[:, :, 1] << 3) | q[:, :, 2]
    counts = np.bincount(idx.ravel(), minlength=512)
    top8_ratio = float(np.sum(np.partition(counts, -8)[-8:]) / max(idx.size, 1))

    # Full-res center 256x256 Laplacian variance detects optical blur invisible at 160px.
    cw, ch = min(256, w), min(256, h)
    left = (w - cw) // 2
    top = (h - ch) // 2
    crop = img.crop((left, top, left + cw, top + ch)).convert("L")
    c_arr = np.asarray(crop, dtype=np.float32)
    if c_arr.shape[0] >= 3 and c_arr.shape[1] >= 3:
        lap = (
            c_arr[:-2, 1:-1]
            + c_arr[2:, 1:-1]
            + c_arr[1:-1, :-2]
            + c_arr[1:-1, 2:]
            - 4.0 * c_arr[1:-1, 1:-1]
        )
        crop_lap = float(np.var(lap))
    else:
        crop_lap = 0.0

    return {
        "edge": edge_density,
        "flat": flat_ratio,
        "top8": top8_ratio,
        "txtR": text_ratio,
        "crop_lap": crop_lap,
        "ar": ar,
    }


def _webp_or_jpeg_fallback(
    *,
    quality: int,
    method: int,
    fallback_subsampling: int = 0,
    fallback_quality: int = 85,
) -> tuple[str, int, int, int]:
    """Return (codec, quality, method, subsampling); never emit AVIF."""
    if _HAS_WEBP:
        return "webp", quality, method, -1
    return "jpeg", fallback_quality, -1, fallback_subsampling


def _decide_from_features(
    w: int,
    h: int,
    feats: dict[str, float],
    profile: ImageProfile,
    intent: str,
    feature_ms: float,
    *,
    force_webp: bool = False,
) -> PrepDecision:
    max_dim = max(w, h)
    edge = feats["edge"]
    flat = feats["flat"]
    top8 = feats["top8"]
    txt_r = feats["txtR"]
    crop_lap = feats["crop_lap"]
    ar = feats["ar"]

    is_flat_ui = flat >= 0.80 and top8 >= 0.82 and crop_lap >= 300.0
    is_doc_text = (edge >= 0.16 and top8 >= 0.78) or (txt_r >= 0.20 and edge >= 0.15)
    is_soft_detail = crop_lap < 200.0
    is_tall_doc = ar >= 1.65 and (is_doc_text or intent == "ocr_dense")

    common = {
        "intent": intent,
        "is_flat_ui": is_flat_ui,
        "is_doc_text": is_doc_text,
        "is_soft_detail": is_soft_detail,
        "is_tall_doc": is_tall_doc,
        "edge_density": round(edge, 4),
        "flat_ratio": round(flat, 4),
        "top8_ratio": round(top8, 4),
        "text_ratio": round(txt_r, 4),
        "crop_lap": round(crop_lap, 2),
        "aspect_ratio": round(ar, 3),
        "feature_ms": round(feature_ms, 3),
    }

    # C1_CRITICAL_DETAIL
    if intent == "explicit_hq" or (intent == "imprint_medical" and is_soft_detail):
        target = 1280 if (intent == "explicit_hq" and is_soft_detail) else 1024
        rfilter = "lanczos" if intent == "explicit_hq" else "hamming"
        codec, q, m, sub = _webp_or_jpeg_fallback(quality=78, method=1, fallback_subsampling=0, fallback_quality=85)
        return PrepDecision(
            prep_class="C1_CRITICAL_DETAIL",
            codec=codec,
            max_edge=min(max_dim, target),
            quality=q,
            method=m,
            resize_filter=rfilter,
            subsampling=sub,
            **common,
        )

    # C2_TALL_OCR: preserve >=768 short edge (up to 1440 long edge -> 768x1365 on 1080x1920)
    if is_tall_doc:
        codec, q, m, sub = _webp_or_jpeg_fallback(quality=78, method=0, fallback_subsampling=0, fallback_quality=85)
        return PrepDecision(
            prep_class="C2_TALL_OCR",
            codec=codec,
            max_edge=min(max_dim, _TALL_LONG_EDGE_CAP),
            quality=q,
            method=m,
            resize_filter="hamming",
            subsampling=sub,
            short_edge_cap=_TALL_SHORT_EDGE_CAP,
            **common,
        )

    # C3_DENSE_OCR
    if is_doc_text or intent == "ocr_dense":
        codec, q, m, sub = _webp_or_jpeg_fallback(quality=78, method=0, fallback_subsampling=0, fallback_quality=85)
        return PrepDecision(
            prep_class="C3_DENSE_OCR",
            codec=codec,
            max_edge=min(max_dim, 1024),
            quality=q,
            method=m,
            resize_filter="hamming",
            subsampling=sub,
            **common,
        )

    # C4_FLAT_UI
    if is_flat_ui or intent == "diagram_code":
        codec, q, m, sub = _webp_or_jpeg_fallback(quality=78, method=0, fallback_subsampling=0, fallback_quality=85)
        return PrepDecision(
            prep_class="C4_FLAT_UI",
            codec=codec,
            max_edge=min(max_dim, 1024),
            quality=q,
            method=m,
            resize_filter="hamming",
            subsampling=sub,
            **common,
        )

    # C5_SCENE_FAST: fast JPEG 4:2:0 for simple small_vision_fast scenes
    if not force_webp and profile == "small_vision_fast" and (intent == "scene_simple" or edge < 0.08):
        return PrepDecision(
            prep_class="C5_SCENE_FAST",
            codec="jpeg",
            max_edge=min(max_dim, 512),
            quality=76,
            method=-1,
            resize_filter="bilinear",
            subsampling=2,
            **common,
        )

    # C6_MIXED_DEFAULT
    target = 1024 if profile == "large_vision_hq" else 768
    codec, q, m, sub = _webp_or_jpeg_fallback(quality=76, method=0, fallback_subsampling=2, fallback_quality=76)
    return PrepDecision(
        prep_class="C6_MIXED_DEFAULT",
        codec=codec,
        max_edge=min(max_dim, target),
        quality=q,
        method=m,
        resize_filter="hamming",
        subsampling=sub,
        **common,
    )


def _can_passthrough(
    fmt: str,
    w: int,
    h: int,
    byte_len: int,
    profile: ImageProfile,
    intent: str,
) -> bool:
    if intent == "explicit_hq" or byte_len > _PASSTHROUGH_MAX_BYTES:
        return False
    max_dim = max(w, h)
    if max_dim <= 0:
        return False
    if profile == "large_vision_hq":
        return fmt == "WEBP" and max_dim <= 1024
    return fmt in ("WEBP", "JPEG") and max_dim <= 768


def classify_image_prep(
    img_or_bytes: Image.Image | bytes,
    profile: ImageProfile,
    query_text: str = "",
) -> PrepDecision:
    """Classify an image (bytes or already-decoded RGB Image) into an adaptive prep class.

    For `bytes`, checks header-only `C0_PASSTHROUGH` first (0 full decode); otherwise decodes
    once to RGB and extracts `BILINEAR-160` + `center-256 crop_lap` features.
    """
    t0 = time.perf_counter()
    intent = _detect_intent(query_text)

    if isinstance(img_or_bytes, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(img_or_bytes)
        probe = _probe_header(raw_bytes)
        if probe is not None:
            fmt, pw, ph = probe
            if _can_passthrough(fmt, pw, ph, len(raw_bytes), profile, intent):
                ar = max(pw / max(ph, 1), ph / max(pw, 1))
                return PrepDecision(
                    prep_class="C0_PASSTHROUGH",
                    codec=fmt.lower(),
                    max_edge=max(pw, ph),
                    quality=0,
                    method=-1,
                    resize_filter="none",
                    subsampling=-1,
                    intent=intent,
                    aspect_ratio=round(ar, 3),
                    feature_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    passthrough=True,
                )
        img, _ = _decode_image_rgb(raw_bytes)
    else:
        img = img_or_bytes

    feats = _fast_features_from_rgb(img)
    feature_ms = (time.perf_counter() - t0) * 1000.0
    return _decide_from_features(img.width, img.height, feats, profile, intent, feature_ms)


def _decode_image_rgb(
    raw_bytes: bytes,
    *,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    draft_edge: int = 0,
) -> tuple[Image.Image, str]:
    """Validate upload bounds, guard against decompression bombs, bake EXIF, and flatten alpha."""
    if not raw_bytes:
        raise ValueError("Empty image payload")
    if max_bytes > 0 and len(raw_bytes) > max_bytes:
        limit_mb = max(1, round(max_bytes / (1024 * 1024)))
        raise OverflowError(f"Image payload exceeds {limit_mb} MB limit")

    orig_mime = detect_image_content_type(raw_bytes)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            width, height = opened.size
            if width <= 0 or height <= 0:
                raise ValueError("Invalid image dimensions")
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"Image resolution {width}x{height} exceeds {MAX_IMAGE_PIXELS // 1_000_000} MP limit"
                )
            # Only invoke libjpeg draft() on >=2x downscales to preserve fine-print resolution.
            if draft_edge > 0 and (opened.format or "").upper() == "JPEG" and max(width, height) >= draft_edge * 2:
                opened.draft("RGB", (draft_edge, draft_edge))
            transposed = ImageOps.exif_transpose(opened)
            if transposed.mode in ("RGBA", "LA", "PA") or (
                transposed.mode == "P" and "transparency" in transposed.info
            ):
                rgba = transposed.convert("RGBA")
                canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                canvas.alpha_composite(rgba)
                rgb = canvas.convert("RGB")
            elif transposed.mode == "RGB":
                rgb = transposed.copy()
            else:
                rgb = transposed.convert("RGB")
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Unsupported or corrupted image payload: {exc}") from exc

    return rgb, orig_mime


def _resize_for_decision(img: Image.Image, decision: PrepDecision) -> Image.Image:
    """Resize in-place according to PrepDecision without ever upscaling."""
    w, h = img.size
    rfilter = _RESAMPLE_MAP.get(decision.resize_filter, Image.Resampling.HAMMING)
    if decision.short_edge_cap > 0:
        short_dim = min(w, h)
        long_dim = max(w, h)
        scale = min(1.0, decision.short_edge_cap / max(short_dim, 1), decision.max_edge / max(long_dim, 1))
        if scale < 1.0:
            tw = max(1, round(w * scale))
            th = max(1, round(h * scale))
            return img.resize((tw, th), rfilter)
        return img

    if decision.max_edge > 0 and max(w, h) > decision.max_edge:
        img.thumbnail((decision.max_edge, decision.max_edge), rfilter)
    return img


def _encode_for_decision(img: Image.Image, decision: PrepDecision) -> tuple[bytes, str]:
    """Encode RGB image using WEBP (method 0/1) or JPEG (optimize=False). Never emits AVIF."""
    buf = io.BytesIO()
    if decision.codec == "webp" and _HAS_WEBP:
        method = 1 if decision.method == 1 else 0
        img.save(buf, format="WEBP", quality=decision.quality, method=method)
        return buf.getvalue(), "image/webp"
    subsampling = decision.subsampling if decision.subsampling in (0, 2) else 2
    img.save(buf, format="JPEG", quality=decision.quality or 76, subsampling=subsampling, optimize=False)
    return buf.getvalue(), "image/jpeg"


def _prewarm_hq_vlm_cache(
    img: Image.Image,
    archival_bytes: bytes,
    archival_sha256: str,
) -> str:
    """Reuse already-decoded RGB Image to warm _VLM_CACHE under (archival_sha256[:24], 'large_vision_hq')."""
    cache_key = (archival_sha256[:24], "large_vision_hq")
    arch_w, arch_h = img.size
    arch_kb = max(1, round(len(archival_bytes) / 1024))

    # Fast path: archival WebP is already <=1024px and <=48 KB -> zero extra encode.
    if len(archival_bytes) <= _PASSTHROUGH_MAX_BYTES and max(arch_w, arch_h) <= 1024:
        data_uri = "data:image/webp;base64," + base64.b64encode(archival_bytes).decode("ascii")
        meta = {
            "orig_w": arch_w,
            "orig_h": arch_h,
            "sent_w": arch_w,
            "sent_h": arch_h,
            "raw_kb": arch_kb,
            "sent_kb": arch_kb,
        }
        prep_meta = {
            "prep_class": "C0_PASSTHROUGH",
            "codec": "webp",
            "quality": 0,
            "method": -1,
            "resize_filter": "none",
            "passthrough": True,
        }
        _store_vlm_cache(cache_key, data_uri, meta, prep_meta)
        return "C0_PASSTHROUGH"

    t_feat = time.perf_counter()
    feats = _fast_features_from_rgb(img)
    feat_ms = (time.perf_counter() - t_feat) * 1000.0
    decision = _decide_from_features(
        arch_w,
        arch_h,
        feats,
        "large_vision_hq",
        "scene_simple",
        feat_ms,
        force_webp=True,
    )
    resized = _resize_for_decision(img, decision)
    sent_w, sent_h = resized.size
    vlm_bytes, vlm_mime = _encode_for_decision(resized, decision)
    data_uri = f"data:{vlm_mime};base64," + base64.b64encode(vlm_bytes).decode("ascii")
    meta = {
        "orig_w": arch_w,
        "orig_h": arch_h,
        "sent_w": sent_w,
        "sent_h": sent_h,
        "raw_kb": arch_kb,
        "sent_kb": max(1, round(len(vlm_bytes) / 1024)),
    }
    prep_meta = {
        "prep_class": decision.prep_class,
        "codec": "webp" if vlm_mime == "image/webp" else "jpeg",
        "quality": decision.quality,
        "method": decision.method,
        "resize_filter": decision.resize_filter,
        "passthrough": False,
    }
    _store_vlm_cache(cache_key, data_uri, meta, prep_meta)
    return decision.prep_class


def optimize_image_for_storage(
    raw_bytes: bytes,
    *,
    max_edge: int = 1600,
    quality: int = 82,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    prewarm_vlm: bool = True,
) -> tuple[bytes, dict[str, Any]]:
    """Convert any uploaded image into a stripped, aspect-preserved canonical WebP archive asset."""
    with trace_span(
        "media",
        "optimize_storage",
        attributes={"max_edge": max_edge, "quality": quality, "prewarm_vlm": prewarm_vlm},
        inputs={"raw_bytes": len(raw_bytes), "max_edge": max_edge, "quality": quality, "prewarm_vlm": prewarm_vlm},
    ) as sp:
        img, orig_mime = _decode_image_rgb(raw_bytes, max_bytes=max_bytes)
        orig_w, orig_h = img.size
        if max_edge > 0 and max(orig_w, orig_h) > max_edge:
            img.thumbnail((max_edge, max_edge), Image.Resampling.HAMMING)

        arch_w, arch_h = img.size
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=quality, method=1)
        out_bytes = buf.getvalue()
        sha256 = hashlib.sha256(out_bytes).hexdigest()

        vlm_prewarm_class = ""
        if prewarm_vlm:
            vlm_prewarm_class = _prewarm_hq_vlm_cache(img, out_bytes, sha256)

        raw_kb = max(1, round(len(raw_bytes) / 1024))
        stored_kb = max(1, round(len(out_bytes) / 1024))
        saved_pct = round(max(0.0, (1.0 - len(out_bytes) / max(len(raw_bytes), 1)) * 100.0), 1)
        meta: dict[str, Any] = {
            "sha256": sha256,
            "content_type": "image/webp",
            "orig_content_type": orig_mime,
            "orig_w": orig_w,
            "orig_h": orig_h,
            "width": arch_w,
            "height": arch_h,
            "raw_kb": raw_kb,
            "stored_kb": stored_kb,
            "raw_bytes": len(raw_bytes),
            "stored_bytes": len(out_bytes),
            "saved_pct": saved_pct,
        }
        out: dict[str, Any] = {
            "orig_w": orig_w,
            "orig_h": orig_h,
            "width": arch_w,
            "height": arch_h,
            "raw_kb": raw_kb,
            "stored_kb": stored_kb,
            "saved_pct": saved_pct,
            "orig_content_type": orig_mime,
            "content_type": "image/webp",
            "method": 1,
            "resize_filter": "hamming",
            "prewarm_vlm": prewarm_vlm,
            "vlm_prewarm_class": vlm_prewarm_class,
        }
        sp.set_attributes(**out)
        sp.set_outputs(**out)
        return out_bytes, meta


def compress_image_for_vlm(
    raw_bytes: bytes,
    profile: ImageProfile,
    *,
    query_text: str = "",
) -> tuple[str, dict[str, int]]:
    """Adaptive single-decode image prep into WebP or JPEG 4:2:0 data URI with LRU caching."""
    with trace_span(
        "media",
        "compress_vlm",
        attributes={"profile": profile},
        inputs={"profile": profile, "raw_bytes": len(raw_bytes)},
    ) as sp:
        if profile == "none":
            raise ValueError("Cannot compress image with profile='none'")
        cache_key = (hashlib.sha256(raw_bytes).hexdigest()[:24], profile)
        cached = _get_vlm_cache(cache_key)
        if cached is not None:
            data_uri, meta_copy, prep_meta = cached
            out: dict[str, Any] = {
                **meta_copy,
                "saved_kb": max(0, meta_copy["raw_kb"] - meta_copy["sent_kb"]),
                "prep_class": prep_meta.get("prep_class", ""),
                "codec": prep_meta.get("codec", "webp"),
                "quality": prep_meta.get("quality", 0),
                "method": prep_meta.get("method", -1),
                "resize_filter": prep_meta.get("resize_filter", "none"),
                "feature_ms": 0.0,
                "encode_ms": 0.0,
                "passthrough": bool(prep_meta.get("passthrough", False)),
                "cache_hit": True,
            }
            sp.set_attributes(**out)
            sp.set_outputs(**out)
            return data_uri, meta_copy

        intent = _detect_intent(query_text)
        t_feat = time.perf_counter()
        passthrough = False
        probe = _probe_header(raw_bytes)
        if probe is not None:
            fmt, pw, ph = probe
            if _can_passthrough(fmt, pw, ph, len(raw_bytes), profile, intent):
                feature_ms = (time.perf_counter() - t_feat) * 1000.0
                encode_ms = 0.0
                orig_w = sent_w = pw
                orig_h = sent_h = ph
                out_bytes = raw_bytes
                out_mime = "image/webp" if fmt == "WEBP" else "image/jpeg"
                decision = PrepDecision(
                    prep_class="C0_PASSTHROUGH",
                    codec=fmt.lower(),
                    max_edge=max(pw, ph),
                    quality=0,
                    method=-1,
                    resize_filter="none",
                    subsampling=-1,
                    intent=intent,
                    aspect_ratio=round(max(pw / max(ph, 1), ph / max(pw, 1)), 3),
                    feature_ms=round(feature_ms, 3),
                    passthrough=True,
                )
                passthrough = True

        if not passthrough:
            # Draft at 1024 only for >=2048px JPEGs so C3_DENSE_OCR never loses 1024px resolution.
            draft_edge = 1024 if (probe is not None and probe[0] == "JPEG" and max(probe[1], probe[2]) >= 2048) else 0
            img, _ = _decode_image_rgb(raw_bytes, draft_edge=draft_edge)
            orig_w, orig_h = img.size
            t_cls = time.perf_counter()
            feats = _fast_features_from_rgb(img)
            feature_ms = (time.perf_counter() - t_cls) * 1000.0
            decision = _decide_from_features(orig_w, orig_h, feats, profile, intent, feature_ms)

            t_enc = time.perf_counter()
            resized = _resize_for_decision(img, decision)
            sent_w, sent_h = resized.size
            out_bytes, out_mime = _encode_for_decision(resized, decision)
            encode_ms = (time.perf_counter() - t_enc) * 1000.0

        data_uri = f"data:{out_mime};base64," + base64.b64encode(out_bytes).decode("ascii")
        meta = {
            "orig_w": orig_w,
            "orig_h": orig_h,
            "sent_w": sent_w,
            "sent_h": sent_h,
            "raw_kb": max(1, round(len(raw_bytes) / 1024)),
            "sent_kb": max(1, round(len(out_bytes) / 1024)),
        }
        prep_meta = {
            "prep_class": decision.prep_class,
            "codec": decision.codec,
            "quality": decision.quality,
            "method": decision.method,
            "resize_filter": decision.resize_filter,
            "passthrough": passthrough,
        }
        _store_vlm_cache(cache_key, data_uri, meta, prep_meta)

        out = {
            **meta,
            "saved_kb": max(0, meta["raw_kb"] - meta["sent_kb"]),
            **prep_meta,
            "feature_ms": round(feature_ms, 3),
            "encode_ms": round(encode_ms, 3),
            "cache_hit": False,
        }
        sp.set_attributes(**out)
        sp.set_outputs(**out)
        return data_uri, meta
