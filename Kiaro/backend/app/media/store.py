"""Bounded L1 RAM LRU/TTL media store and atomic L2 content-addressed disk cache."""
from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from app.contracts import MediaAssetRef
from app.media.compress import (
    DEFAULT_MAX_IMAGE_BYTES,
    detect_image_content_type,
    optimize_image_for_storage,
)
from app.telemetry.logging import log_event

_CONTENT_MEDIA_ID_RE = re.compile(r"^img_([0-9a-f]{32})_([0-9a-f]{6})$")
_AUDIO_ID_RE = re.compile(r"^aud_([0-9a-f]{32})_([0-9a-f]{6})$")
_LEGACY_MEDIA_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_HASH32_RE = re.compile(r"^[0-9a-f]{32}$")
_CONTENT_EXT_MAP = {
    "image/webp": "webp",
    "image/jpeg": "jpg",
    "image/png": "png",
    "image/gif": "gif",
}
_AUDIO_EXT_MAP = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/webm": "webm",
    "audio/ogg": "ogg",
    "audio/mp4": "m4a",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "audio/aac": "m4a",
    "audio/flac": "flac",
    "audio/mpeg": "mp3",
}
_AUDIO_MIME_BY_EXT = {
    "wav": "audio/wav",
    "webm": "audio/webm",
    "ogg": "audio/ogg",
    "m4a": "audio/mp4",
    "flac": "audio/flac",
    "mp3": "audio/mpeg",
}
AUDIO_EXTENSIONS: tuple[str, ...] = ("wav", "webm", "ogg", "m4a", "mp3", "flac")
_ALL_DISK_EXTS: tuple[str, ...] = ("webp", *AUDIO_EXTENSIONS)


def make_audio_id(sha256_hex: str) -> str:
    """Create a unique per-upload audio ID embedding the content SHA-256 prefix."""
    digest = sha256_hex.lower()[:32]
    if not _HASH32_RE.fullmatch(digest):
        digest = hashlib.sha256(sha256_hex.encode("utf-8")).hexdigest()[:32]
    return f"aud_{digest}_{uuid.uuid4().hex[:6]}"


def parse_audio_id_hash(audio_id: str) -> str | None:
    """Extract the 32-hex content hash from an audio_id, or None if invalid."""
    m = _AUDIO_ID_RE.fullmatch((audio_id or "").strip())
    return m.group(1) if m else None


def is_valid_audio_id(audio_id: str) -> bool:
    """Return True if audio_id matches content-addressed `aud_<32hex>_<6hex>` format."""
    return bool(_AUDIO_ID_RE.fullmatch((audio_id or "").strip()))


def extension_for_audio_content_type(content_type: str) -> str:
    clean = (content_type or "").split(";")[0].strip().lower()
    return _AUDIO_EXT_MAP.get(clean, "wav")


def content_type_for_audio_extension(ext: str) -> str:
    return _AUDIO_MIME_BY_EXT.get((ext or "").lstrip(".").lower(), "application/octet-stream")


@dataclass
class AudioRecord:
    audio_id: str
    sha256: str = ""
    r2_key: str = ""
    content_type: str = "audio/wav"
    audio_kb: int = 0
    duration_s: float = 0.0
    storage: Literal["", "disk", "r2"] = ""
    url: str = ""
    deduplicated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "audio_id": self.audio_id,
            "sha256": self.sha256,
            "r2_key": self.r2_key,
            "content_type": self.content_type,
            "audio_kb": self.audio_kb,
            "duration_s": self.duration_s,
            "storage": self.storage,
            "url": self.url or f"/api/v1/audio/{self.audio_id}",
            "deduplicated": self.deduplicated,
        }


def make_content_media_id(sha256_hex: str) -> str:
    """Create a unique per-upload ID embedding the content SHA-256 prefix for stateless R2 lookups."""
    digest = sha256_hex.lower()[:32]
    if not _HASH32_RE.fullmatch(digest):
        digest = hashlib.sha256(sha256_hex.encode("utf-8")).hexdigest()[:32]
    return f"img_{digest}_{uuid.uuid4().hex[:6]}"


def parse_media_id_hash(media_id: str) -> str | None:
    """Extract the 32-hex content hash from a content-addressed media_id, or None for legacy IDs."""
    m = _CONTENT_MEDIA_ID_RE.fullmatch((media_id or "").strip())
    return m.group(1) if m else None


def is_valid_media_id(media_id: str) -> bool:
    """Return True if media_id matches content-addressed or legacy 16-hex format."""
    cleaned = (media_id or "").strip()
    return bool(_CONTENT_MEDIA_ID_RE.fullmatch(cleaned) or _LEGACY_MEDIA_ID_RE.fullmatch(cleaned))


def build_r2_object_key(prefix: str, content_hash: str, ext: str = "webp") -> str:
    """Build a sharded immutable R2 object key: `{prefix}/{h[:2]}/{h}.{ext}`."""
    norm_prefix = "/".join(seg for seg in (prefix or "").strip("/").split("/") if seg)
    h = content_hash.lower()[:32]
    clean_ext = ext.lstrip(".").lower() or "webp"
    rel = f"{h[:2]}/{h}.{clean_ext}"
    return f"{norm_prefix}/{rel}" if norm_prefix else rel


@dataclass
class MediaRecord:
    media_id: str
    sha256: str = ""
    r2_key: str = ""
    content_type: str = "image/webp"
    orig_kb: int = 0
    stored_kb: int = 0
    saved_pct: float = 0.0
    width: int = 0
    height: int = 0
    storage: Literal["memory", "disk", "r2"] = "memory"
    url: str = ""
    deduplicated: bool = False
    ephemeral: bool = False

    def to_asset_ref(self) -> MediaAssetRef:
        return MediaAssetRef(
            media_id=self.media_id,
            sha256=self.sha256,
            r2_key=self.r2_key,
            content_type=self.content_type,
            orig_kb=self.orig_kb,
            stored_kb=self.stored_kb,
            width=self.width,
            height=self.height,
            storage=self.storage,
            url=self.url,
        )

    def to_upload_dict(self) -> dict[str, Any]:
        return {
            "media_id": self.media_id,
            "raw_kb": self.orig_kb,
            "stored_kb": self.stored_kb,
            "saved_pct": self.saved_pct,
            "content_type": self.content_type,
            "width": self.width,
            "height": self.height,
            "r2_key": self.r2_key,
            "storage": self.storage,
            "url": self.url or f"/api/v1/media/{self.media_id}",
            "deduplicated": self.deduplicated,
            "ephemeral": self.ephemeral,
        }


@dataclass
class _CacheEntry:
    data: bytes
    expires_at: float
    record: MediaRecord | None = None


class MediaStore:
    """Thread-safe bounded L1 RAM LRU + TTL store for uploaded images and live frames."""

    def __init__(
        self,
        ttl_seconds: float = 600.0,
        *,
        max_bytes: int = 32 * 1024 * 1024,
        max_items: int = 128,
    ) -> None:
        self._ttl = float(ttl_seconds)
        self._max_bytes = max(1, int(max_bytes))
        self._max_items = max(1, int(max_items))
        self._lock = threading.Lock()
        self._items: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._total_bytes = 0

    def _evict_expired_locked(self, now: float) -> int:
        expired = [k for k, entry in self._items.items() if entry.expires_at <= now]
        for k in expired:
            removed = self._items.pop(k)
            self._total_bytes -= len(removed.data)
        return len(expired)

    def _store_locked(
        self,
        media_id: str,
        data: bytes,
        now: float,
        record: MediaRecord | None = None,
    ) -> tuple[int, int]:
        evicted_expired = self._evict_expired_locked(now)
        evicted_lru = 0
        if media_id in self._items:
            old = self._items.pop(media_id)
            self._total_bytes -= len(old.data)
            if record is None:
                record = old.record

        # Allow a single oversized item only when the cache is otherwise empty.
        while self._items and (
            len(self._items) >= self._max_items
            or (self._total_bytes + len(data) > self._max_bytes)
        ):
            _, oldest = self._items.popitem(last=False)
            self._total_bytes -= len(oldest.data)
            evicted_lru += 1

        self._items[media_id] = _CacheEntry(data=data, expires_at=now + self._ttl, record=record)
        self._total_bytes += len(data)
        return evicted_expired, evicted_lru

    def put(self, raw_bytes: bytes) -> str:
        """Backward-compatible raw-byte insert preserving exact payload bytes and unique ID."""
        media_id = uuid.uuid4().hex[:16]
        now = time.monotonic()
        with self._lock:
            evicted_exp, evicted_lru = self._store_locked(media_id, raw_bytes, now)
            active = len(self._items)
        log_event(
            "media",
            "store_put",
            media_id=media_id,
            raw_kb=max(1, round(len(raw_bytes) / 1024)),
            active_items=active,
            evicted=evicted_exp + evicted_lru,
        )
        return media_id

    def put_cached(
        self,
        media_id: str,
        data: bytes,
        record: MediaRecord | None = None,
    ) -> None:
        """Populate or refresh an L1 cache entry under a specific media_id."""
        now = time.monotonic()
        with self._lock:
            self._store_locked(media_id, data, now, record=record)

    def put_with_meta(
        self,
        raw_bytes: bytes,
        *,
        optimize: bool = True,
        ephemeral: bool = False,
        filename: str = "",
        content_type: str = "",
        archive_max_edge: int = 1600,
        archive_quality: int = 82,
        max_upload_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    ) -> MediaRecord:
        """Optimize (when requested), generate a content-addressed media_id, and store in L1 RAM."""
        if optimize:
            stored_bytes, meta = optimize_image_for_storage(
                raw_bytes,
                max_edge=archive_max_edge,
                quality=archive_quality,
                max_bytes=max_upload_bytes,
                prewarm_vlm=not ephemeral,
            )
            media_id = make_content_media_id(meta["sha256"])
            record = MediaRecord(
                media_id=media_id,
                sha256=meta["sha256"],
                content_type=meta["content_type"],
                orig_kb=meta["raw_kb"],
                stored_kb=meta["stored_kb"],
                saved_pct=meta["saved_pct"],
                width=meta["width"],
                height=meta["height"],
                storage="memory",
                url=f"/api/v1/media/{media_id}",
                ephemeral=ephemeral,
            )
        else:
            digest = hashlib.sha256(raw_bytes).hexdigest()
            media_id = make_content_media_id(digest)
            mime = content_type or detect_image_content_type(raw_bytes)
            kb = max(1, round(len(raw_bytes) / 1024))
            stored_bytes = raw_bytes
            record = MediaRecord(
                media_id=media_id,
                sha256=digest,
                content_type=mime,
                orig_kb=kb,
                stored_kb=kb,
                saved_pct=0.0,
                storage="memory",
                url=f"/api/v1/media/{media_id}",
                ephemeral=ephemeral,
            )

        now = time.monotonic()
        with self._lock:
            evicted_exp, evicted_lru = self._store_locked(media_id, stored_bytes, now, record=record)
            active = len(self._items)
        log_event(
            "media",
            "store_put",
            media_id=media_id,
            raw_kb=record.orig_kb,
            stored_kb=record.stored_kb,
            saved_pct=record.saved_pct,
            ephemeral=ephemeral,
            active_items=active,
            evicted=evicted_exp + evicted_lru,
            filename=filename[:64],
        )
        return record

    def get(self, media_id: str) -> bytes | None:
        now = time.monotonic()
        with self._lock:
            self._evict_expired_locked(now)
            entry = self._items.get(media_id)
            if entry is not None:
                self._items.move_to_end(media_id)
                data: bytes | None = entry.data
            else:
                data = None
        log_event(
            "media",
            "store_get",
            level=logging.DEBUG,
            media_id=media_id,
            hit=data is not None,
        )
        return data

    def get_meta(self, media_id: str) -> MediaRecord | None:
        now = time.monotonic()
        with self._lock:
            self._evict_expired_locked(now)
            entry = self._items.get(media_id)
            return entry.record if entry is not None else None

    def update_meta(self, media_id: str, record: MediaRecord) -> None:
        with self._lock:
            entry = self._items.get(media_id)
            if entry is not None:
                entry.record = record

    def persist(self, media_id: str) -> MediaRecord | None:
        return self.get_meta(media_id)

    def put_audio(
        self,
        audio_bytes: bytes,
        *,
        content_type: str = "audio/wav",
        duration_s: float = 0.0,
        language: str = "en",
        engine: str = "",
    ) -> AudioRecord | None:
        return None

    def get_audio(
        self,
        audio_id: str,
        *,
        content_type_hint: str = "",
    ) -> tuple[bytes, str] | None:
        return None

    def delete_audio(self, audio_id: str) -> bool:
        return False

    def get_url(self, media_id: str, *, expires_s: int = 3600) -> str | None:
        if not is_valid_media_id(media_id):
            return None
        return f"/api/v1/media/{media_id}"

    def flush(self, timeout_s: float = 5.0) -> bool:
        return True

    def close(self, timeout_s: float = 5.0) -> None:
        return None

    def sync_local_to_remote(self, *, limit: int = 5000) -> dict[str, Any]:
        return {"synced": False, "reason": "local_memory_only"}

    def stats(self) -> dict[str, int]:
        now = time.monotonic()
        with self._lock:
            self._evict_expired_locked(now)
            return {
                "items": len(self._items),
                "bytes": self._total_bytes,
                "max_bytes": self._max_bytes,
                "max_items": self._max_items,
            }

    def backend_info(self) -> dict[str, Any]:
        return {
            "mode": "memory",
            "r2_configured": False,
            "r2_healthy": False,
            "ram_cache": self.stats(),
        }


class LocalDiskMediaCache:
    """Atomic, size-bounded content-addressed L2 disk cache (`{root}/{h[:2]}/{h}.webp`)."""

    def __init__(self, root_dir: Path, *, max_bytes: int = 256 * 1024 * 1024) -> None:
        self._root = Path(root_dir)
        self._max_bytes = max(1, int(max_bytes))
        self._lock = threading.Lock()
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root_dir(self) -> Path:
        return self._root

    def _object_path(self, content_hash: str, ext: str = "webp") -> Path:
        h = content_hash.lower()[:32]
        if not _HASH32_RE.fullmatch(h):
            raise ValueError("Invalid content hash for disk cache")
        clean_ext = ext.lstrip(".").lower() or "webp"
        if clean_ext not in _ALL_DISK_EXTS:
            raise ValueError("Unsupported disk cache extension")
        return self._root / h[:2] / f"{h}.{clean_ext}"

    def _prune_locked(self) -> int:
        files: list[tuple[float, int, Path]] = []
        total = 0
        for ext in _ALL_DISK_EXTS:
            for p in self._root.rglob(f"*.{ext}"):
                try:
                    st = p.stat()
                except OSError:
                    continue
                total += st.st_size
                files.append((st.st_mtime, st.st_size, p))
        if total <= self._max_bytes:
            return 0
        files.sort(key=lambda item: item[0])
        removed = 0
        for _, size, p in files:
            if total <= self._max_bytes:
                break
            try:
                p.unlink()
                total -= size
                removed += 1
            except OSError:
                continue
        return removed

    def put_object(self, content_hash: str, data: bytes, *, ext: str = "webp") -> Path:
        target = self._object_path(content_hash, ext=ext)
        h = content_hash.lower()[:32]
        with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file():
                try:
                    os.utime(target, None)
                except OSError:
                    pass
                return target
            tmp = target.parent / f".{h}.{uuid.uuid4().hex[:8]}.tmp"
            try:
                tmp.write_bytes(data)
                os.replace(tmp, target)
            except Exception:
                try:
                    if tmp.exists():
                        tmp.unlink()
                except OSError:
                    pass
                raise
            self._prune_locked()
            return target

    def get_object(self, content_hash: str, *, ext: str = "webp") -> bytes | None:
        try:
            target = self._object_path(content_hash, ext=ext)
        except ValueError:
            return None
        with self._lock:
            if not target.is_file():
                return None
            try:
                return target.read_bytes()
            except OSError:
                return None

    def delete_object(self, content_hash: str, *, ext: str = "webp") -> bool:
        try:
            target = self._object_path(content_hash, ext=ext)
        except ValueError:
            return False
        with self._lock:
            if not target.is_file():
                return False
            try:
                target.unlink()
                return True
            except OSError:
                return False

    def put(self, content_hash: str, data: bytes) -> Path:
        return self.put_object(content_hash, data, ext="webp")

    def get(self, content_hash: str) -> bytes | None:
        return self.get_object(content_hash, ext="webp")

    def has(self, content_hash: str, *, ext: str = "webp") -> bool:
        try:
            return self._object_path(content_hash, ext=ext).is_file()
        except ValueError:
            return False

    def iter_objects(self, *, limit: int = 5000) -> list[tuple[str, bytes]]:
        results: list[tuple[str, bytes]] = []
        with self._lock:
            for p in sorted(self._root.rglob("*.webp")):
                if len(results) >= limit:
                    break
                stem = p.stem.lower()
                if not _HASH32_RE.fullmatch(stem):
                    continue
                try:
                    results.append((stem, p.read_bytes()))
                except OSError:
                    continue
        return results

    def iter_objects_by_ext(
        self,
        exts: tuple[str, ...],
        *,
        limit: int = 5000,
    ) -> list[tuple[str, str, bytes]]:
        results: list[tuple[str, str, bytes]] = []
        with self._lock:
            for ext in exts:
                clean_ext = ext.lstrip(".").lower()
                for p in sorted(self._root.rglob(f"*.{clean_ext}")):
                    if len(results) >= limit:
                        return results
                    stem = p.stem.lower()
                    if not _HASH32_RE.fullmatch(stem):
                        continue
                    try:
                        results.append((stem, clean_ext, p.read_bytes()))
                    except OSError:
                        continue
        return results

    def stats(self) -> dict[str, int]:
        count = 0
        total = 0
        with self._lock:
            for ext in _ALL_DISK_EXTS:
                for p in self._root.rglob(f"*.{ext}"):
                    try:
                        total += p.stat().st_size
                        count += 1
                    except OSError:
                        continue
        return {"files": count, "bytes": total, "max_bytes": self._max_bytes}


def extension_for_content_type(content_type: str) -> str:
    return _CONTENT_EXT_MAP.get((content_type or "").lower(), "webp")
