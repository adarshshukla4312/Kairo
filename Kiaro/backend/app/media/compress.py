"""Adaptive image optimization for durable WebP archival and VLM inference."""
from __future__ import annotations

import base64
import hashlib
import io
import re
import threading
from collections import OrderedDict
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from app.contracts import ImageProfile
from app.telemetry.tracing import trace_span

DEFAULT_MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
_VLM_CACHE_MAX_ITEMS = 32

_FINE_TEXT_CUE_RE = re.compile(
    r"\b(read|label|text|written|ingredients?|dosage|mg|ml|expiry|expired|fine\s+print|code|equation|math|number|price|menu|sign)\b",
    re.IGNORECASE,
)

PROFILE_SPECS: dict[ImageProfile, tuple[int, int]] = {
    "none": (0, 0),
    "small_vision_fast": (512, 72),
    "small_vision_text": (768, 76),
    "large_vision_hq": (1024, 78),
}
_WEBP_PASSTHROUGH_MAX_BYTES = 40 * 1024

_VLM_CACHE_LOCK = threading.Lock()
_VLM_CACHE: OrderedDict[tuple[str, str], tuple[str, dict[str, int]]] = OrderedDict()


def clear_vlm_cache_for_tests() -> None:
    """Clear the in-memory VLM data-URI cache."""
    with _VLM_CACHE_LOCK:
        _VLM_CACHE.clear()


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


def pick_image_profile(is_large_vision: bool, query_text: str) -> ImageProfile:
    if is_large_vision:
        return "large_vision_hq"
    if _FINE_TEXT_CUE_RE.search(query_text):
        return "small_vision_text"
    return "small_vision_fast"


def _decode_image_rgb(
    raw_bytes: bytes,
    *,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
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


def optimize_image_for_storage(
    raw_bytes: bytes,
    *,
    max_edge: int = 1600,
    quality: int = 82,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> tuple[bytes, dict[str, Any]]:
    """Convert any uploaded image into a stripped, aspect-preserved canonical WebP archive asset."""
    with trace_span(
        "media",
        "optimize_storage",
        attributes={"max_edge": max_edge, "quality": quality},
        inputs={"raw_bytes": len(raw_bytes), "max_edge": max_edge, "quality": quality},
    ) as sp:
        img, orig_mime = _decode_image_rgb(raw_bytes, max_bytes=max_bytes)
        orig_w, orig_h = img.size
        if max_edge > 0 and max(orig_w, orig_h) > max_edge:
            img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=quality, method=2)
        out_bytes = buf.getvalue()
        sha256 = hashlib.sha256(out_bytes).hexdigest()
        raw_kb = max(1, round(len(raw_bytes) / 1024))
        stored_kb = max(1, round(len(out_bytes) / 1024))
        saved_pct = round(max(0.0, (1.0 - len(out_bytes) / max(len(raw_bytes), 1)) * 100.0), 1)
        meta: dict[str, Any] = {
            "sha256": sha256,
            "content_type": "image/webp",
            "orig_content_type": orig_mime,
            "orig_w": orig_w,
            "orig_h": orig_h,
            "width": img.width,
            "height": img.height,
            "raw_kb": raw_kb,
            "stored_kb": stored_kb,
            "raw_bytes": len(raw_bytes),
            "stored_bytes": len(out_bytes),
            "saved_pct": saved_pct,
        }
        out = {
            "orig_w": orig_w,
            "orig_h": orig_h,
            "width": img.width,
            "height": img.height,
            "raw_kb": raw_kb,
            "stored_kb": stored_kb,
            "saved_pct": saved_pct,
            "orig_content_type": orig_mime,
            "content_type": "image/webp",
        }
        sp.set_attributes(**out)
        sp.set_outputs(**out)
        return out_bytes, meta


def compress_image_for_vlm(raw_bytes: bytes, profile: ImageProfile) -> tuple[str, dict[str, int]]:
    """Resize preserving aspect ratio, strip EXIF, and encode lean WebP data URI with LRU caching."""
    with trace_span(
        "media",
        "compress_vlm",
        attributes={"profile": profile},
        inputs={"profile": profile, "raw_bytes": len(raw_bytes)},
    ) as sp:
        if profile == "none":
            raise ValueError("Cannot compress image with profile='none'")
        cache_key = (hashlib.sha256(raw_bytes).hexdigest()[:24], profile)
        with _VLM_CACHE_LOCK:
            cached = _VLM_CACHE.get(cache_key)
            if cached is not None:
                _VLM_CACHE.move_to_end(cache_key)
                data_uri, cached_meta = cached
                meta_copy = dict(cached_meta)
                out = {
                    **meta_copy,
                    "saved_kb": max(0, meta_copy["raw_kb"] - meta_copy["sent_kb"]),
                    "codec": "webp",
                    "cache_hit": True,
                }
                sp.set_attributes(**out)
                sp.set_outputs(**out)
                return data_uri, meta_copy

        max_edge, quality = PROFILE_SPECS[profile]
        orig_mime = detect_image_content_type(raw_bytes)
        passthrough = False
        if orig_mime == "image/webp" and len(raw_bytes) <= _WEBP_PASSTHROUGH_MAX_BYTES:
            try:
                with Image.open(io.BytesIO(raw_bytes)) as probe:
                    pw, ph = probe.size
                if pw > 0 and ph > 0 and max(pw, ph) <= max_edge:
                    orig_w, orig_h = pw, ph
                    sent_w, sent_h = pw, ph
                    out_bytes = raw_bytes
                    passthrough = True
            except Exception:
                passthrough = False

        if not passthrough:
            img, _ = _decode_image_rgb(raw_bytes)
            orig_w, orig_h = img.size
            if max_edge > 0 and max(orig_w, orig_h) > max_edge:
                img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            sent_w, sent_h = img.size
            buf = io.BytesIO()
            # Keep 1024px edge on large_vision_hq for 10px fine-print OCR fidelity; WebP eliminates
            # WebP->JPEG 4:4:4 double-transcode bloat (-64% payload bytes vs JPEG 4:4:4 at identical token cost).
            img.save(buf, format="WEBP", quality=quality, method=2)
            out_bytes = buf.getvalue()

        data_uri = "data:image/webp;base64," + base64.b64encode(out_bytes).decode("ascii")
        meta = {
            "orig_w": orig_w,
            "orig_h": orig_h,
            "sent_w": sent_w,
            "sent_h": sent_h,
            "raw_kb": max(1, round(len(raw_bytes) / 1024)),
            "sent_kb": max(1, round(len(out_bytes) / 1024)),
        }
        with _VLM_CACHE_LOCK:
            _VLM_CACHE[cache_key] = (data_uri, dict(meta))
            _VLM_CACHE.move_to_end(cache_key)
            while len(_VLM_CACHE) > _VLM_CACHE_MAX_ITEMS:
                _VLM_CACHE.popitem(last=False)

        out = {
            **meta,
            "saved_kb": max(0, meta["raw_kb"] - meta["sent_kb"]),
            "codec": "webp",
            "passthrough": passthrough,
            "cache_hit": False,
        }
        sp.set_attributes(**out)
        sp.set_outputs(**out)
        return data_uri, meta
