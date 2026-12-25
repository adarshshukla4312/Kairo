"""Zero-dependency Cloudflare R2 S3 client (pure-Python AWS SigV4) and hybrid multi-tier store."""
from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import queue
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Protocol
from urllib.parse import quote, urlsplit
from xml.etree import ElementTree as ET

import requests

from app.config import Settings
from app.media.compress import DEFAULT_MAX_IMAGE_BYTES
from app.media.store import (
    AUDIO_EXTENSIONS,
    AudioRecord,
    LocalDiskMediaCache,
    MediaRecord,
    MediaStore,
    build_r2_object_key,
    content_type_for_audio_extension,
    extension_for_audio_content_type,
    extension_for_content_type,
    is_valid_media_id,
    make_audio_id,
    parse_audio_id_hash,
    parse_media_id_hash,
)
from app.telemetry.logging import log_event
from app.telemetry.tracing import trace_span

_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_KNOWN_REMOTE_KEYS_MAX = 4096
_DEFAULT_CACHE_CONTROL = "public, max-age=31536000, immutable"
_PRIVATE_CACHE_CONTROL = "private, max-age=31536000, immutable"
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _signing_key(secret_access_key: str, date_stamp: str, region: str, service: str = "s3") -> bytes:
    k_date = _hmac_sha256(("AWS4" + secret_access_key).encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, service)
    return _hmac_sha256(k_service, "aws4_request")


def _canonical_uri(path: str) -> str:
    raw = path if path.startswith("/") else f"/{path}"
    segments = [quote(seg, safe="-_.~") for seg in raw.split("/")]
    return "/".join(segments) or "/"


def _canonical_query_string(
    params: dict[str, str] | list[tuple[str, str]] | None,
) -> str:
    if not params:
        return ""
    items = list(params.items()) if isinstance(params, dict) else list(params)
    encoded = sorted((quote(str(k), safe="-_.~"), quote(str(v), safe="-_.~")) for k, v in items)
    return "&".join(f"{k}={v}" for k, v in encoded)


def _format_amz_datetime(now: datetime | None = None) -> tuple[str, str]:
    dt = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return dt.strftime("%Y%m%dT%H%M%SZ"), dt.strftime("%Y%m%d")


def sign_s3_v4_headers(
    *,
    method: str,
    endpoint_url: str,
    path: str,
    query_params: dict[str, str] | None = None,
    payload: bytes = b"",
    access_key_id: str,
    secret_access_key: str,
    region: str = "auto",
    service: str = "s3",
    extra_headers: dict[str, str] | None = None,
    payload_hash: str | None = None,
    now: datetime | None = None,
) -> dict[str, str]:
    """Build AWS Signature Version 4 headers using pure Python stdlib."""
    parsed = urlsplit(endpoint_url)
    host = parsed.netloc
    amz_date, date_stamp = _format_amz_datetime(now)
    content_hash = payload_hash or (hashlib.sha256(payload).hexdigest() if payload else _EMPTY_SHA256)

    canonical_map: dict[str, str] = {
        "host": host,
        "x-amz-content-sha256": content_hash,
        "x-amz-date": amz_date,
    }
    outgoing_extra: dict[str, str] = {}
    for k, v in (extra_headers or {}).items():
        if v is None:
            continue
        clean_k = k.strip().lower()
        clean_v = " ".join(str(v).strip().split())
        canonical_map[clean_k] = clean_v
        outgoing_extra[k] = clean_v

    sorted_keys = sorted(canonical_map.keys())
    canonical_headers = "".join(f"{k}:{canonical_map[k]}\n" for k in sorted_keys)
    signed_headers = ";".join(sorted_keys)
    canonical_req = "\n".join(
        [
            method.upper(),
            _canonical_uri(path),
            _canonical_query_string(query_params),
            canonical_headers,
            signed_headers,
            content_hash,
        ]
    )
    credential_scope = f"{date_stamp}/{region}/{service}/aws4_request"
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            credential_scope,
            hashlib.sha256(canonical_req.encode("utf-8")).hexdigest(),
        ]
    )
    k_sign = _signing_key(secret_access_key, date_stamp, region, service)
    signature = hmac.new(k_sign, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    headers: dict[str, str] = {
        **outgoing_extra,
        "x-amz-date": amz_date,
        "x-amz-content-sha256": content_hash,
        "Authorization": (
            f"AWS4-HMAC-SHA256 Credential={access_key_id}/{credential_scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        ),
    }
    return headers


def presign_s3_v4_url(
    *,
    endpoint_url: str,
    path: str,
    access_key_id: str,
    secret_access_key: str,
    region: str = "auto",
    service: str = "s3",
    expires_s: int = 3600,
    now: datetime | None = None,
) -> str:
    """Generate a SigV4 presigned GET URL using pure Python stdlib (UNSIGNED-PAYLOAD)."""
    parsed = urlsplit(endpoint_url.rstrip("/"))
    host = parsed.netloc
    amz_date, date_stamp = _format_amz_datetime(now)
    credential_scope = f"{date_stamp}/{region}/{service}/aws4_request"
    exp = max(1, min(int(expires_s), 604800))

    query_params: dict[str, str] = {
        "X-Amz-Algorithm": "AWS4-HMAC-SHA256",
        "X-Amz-Credential": f"{access_key_id}/{credential_scope}",
        "X-Amz-Date": amz_date,
        "X-Amz-Expires": str(exp),
        "X-Amz-SignedHeaders": "host",
    }
    canon_qs = _canonical_query_string(query_params)
    canon_uri = _canonical_uri(path)
    canonical_req = "\n".join(
        [
            "GET",
            canon_uri,
            canon_qs,
            f"host:{host}\n",
            "host",
            "UNSIGNED-PAYLOAD",
        ]
    )
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            credential_scope,
            hashlib.sha256(canonical_req.encode("utf-8")).hexdigest(),
        ]
    )
    k_sign = _signing_key(secret_access_key, date_stamp, region, service)
    signature = hmac.new(k_sign, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{endpoint_url.rstrip('/')}{canon_uri}?{canon_qs}&X-Amz-Signature={signature}"


class R2ObjectProtocol(Protocol):
    def put_object(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str = "image/webp",
        cache_control: str = _DEFAULT_CACHE_CONTROL,
        metadata: dict[str, str] | None = None,
        if_none_match: str | None = "*",
    ) -> dict[str, Any]: ...

    def get_object(self, key: str) -> tuple[bytes, dict[str, str]] | None: ...
    def head_object(self, key: str) -> dict[str, str] | None: ...
    def delete_object(self, key: str) -> bool: ...
    def list_objects(self, prefix: str = "", *, max_keys: int = 1000) -> list[dict[str, Any]]: ...
    def head_bucket(self) -> bool: ...
    def create_bucket(self) -> bool: ...
    def presign_get_url(self, key: str, *, expires_s: int = 3600) -> str: ...


class CloudflareR2Client:
    """Thread-safe S3-compatible client for Cloudflare R2 with HTTP keep-alive & zero boto3 overhead."""

    def __init__(
        self,
        endpoint_url: str,
        bucket: str,
        access_key_id: str,
        secret_access_key: str,
        *,
        region: str = "auto",
        timeout_s: float = 10.0,
    ) -> None:
        self._endpoint = endpoint_url.strip().rstrip("/")
        self._bucket = bucket.strip()
        self._access_key_id = access_key_id.strip()
        self._secret_access_key = secret_access_key.strip()
        self._region = (region or "auto").strip()
        self._timeout_s = float(timeout_s)
        self._tls = threading.local()

    def _session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": "KAIRO-Engine/4.0"})
            adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._tls.session = sess
        return sess

    def _bucket_path(self, key: str = "") -> str:
        clean_key = key.lstrip("/")
        return f"/{self._bucket}/{clean_key}" if clean_key else f"/{self._bucket}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        query_params: dict[str, str] | None = None,
        payload: bytes = b"",
        extra_headers: dict[str, str] | None = None,
    ) -> requests.Response:
        url = f"{self._endpoint}{_canonical_uri(path)}"
        last_exc: Exception | None = None
        for attempt in range(2):
            headers = sign_s3_v4_headers(
                method=method,
                endpoint_url=self._endpoint,
                path=path,
                query_params=query_params,
                payload=payload,
                access_key_id=self._access_key_id,
                secret_access_key=self._secret_access_key,
                region=self._region,
                extra_headers=extra_headers,
            )
            try:
                resp = self._session().request(
                    method=method.upper(),
                    url=url,
                    params=query_params,
                    headers=headers,
                    data=payload if payload else None,
                    timeout=self._timeout_s,
                )
            except requests.RequestException as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.25)
                    continue
                raise RuntimeError(
                    f"R2 request failed: {type(exc).__name__}: {str(exc)[:140]}"
                ) from exc

            if resp.status_code in _RETRYABLE_STATUSES and attempt == 0:
                time.sleep(0.25)
                continue
            return resp

        raise RuntimeError(f"R2 request failed: {last_exc}")

    def put_object(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str = "image/webp",
        cache_control: str = _DEFAULT_CACHE_CONTROL,
        metadata: dict[str, str] | None = None,
        if_none_match: str | None = "*",
    ) -> dict[str, Any]:
        extra: dict[str, str] = {
            "Content-Type": content_type,
            "Cache-Control": cache_control,
        }
        if if_none_match is not None:
            extra["If-None-Match"] = if_none_match
        for mk, mv in (metadata or {}).items():
            safe_k = mk.strip().lower().replace("_", "-")
            if safe_k:
                extra[f"x-amz-meta-{safe_k}"] = str(mv)[:128]

        resp = self._request("PUT", self._bucket_path(key), payload=data, extra_headers=extra)
        if resp.status_code in (200, 201):
            return {
                "stored": True,
                "deduplicated": False,
                "key": key,
                "etag": resp.headers.get("ETag", "").strip('"'),
            }
        if resp.status_code == 412 and if_none_match == "*":
            return {"stored": True, "deduplicated": True, "key": key, "etag": ""}
        raise RuntimeError(f"R2 PUT HTTP {resp.status_code}: {resp.text[:160]}")

    def get_object(self, key: str) -> tuple[bytes, dict[str, str]] | None:
        resp = self._request("GET", self._bucket_path(key))
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            raise RuntimeError(f"R2 GET HTTP {resp.status_code}: {resp.text[:160]}")
        return resp.content, {k.lower(): v for k, v in resp.headers.items()}

    def head_object(self, key: str) -> dict[str, str] | None:
        resp = self._request("HEAD", self._bucket_path(key))
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            raise RuntimeError(f"R2 HEAD HTTP {resp.status_code}")
        return {k.lower(): v for k, v in resp.headers.items()}

    def delete_object(self, key: str) -> bool:
        resp = self._request("DELETE", self._bucket_path(key))
        if resp.status_code in (200, 204):
            return True
        if resp.status_code == 404:
            return False
        raise RuntimeError(f"R2 DELETE HTTP {resp.status_code}: {resp.text[:160]}")

    def list_objects(self, prefix: str = "", *, max_keys: int = 1000) -> list[dict[str, Any]]:
        """List objects using paginated S3 ListObjectsV2."""
        results: list[dict[str, Any]] = []
        continuation: str | None = None
        page_limit = max(1, min(int(max_keys), 1000))
        while True:
            qp: dict[str, str] = {"list-type": "2", "max-keys": str(page_limit)}
            if prefix:
                qp["prefix"] = prefix
            if continuation:
                qp["continuation-token"] = continuation
            resp = self._request("GET", self._bucket_path(), query_params=qp)
            if resp.status_code != 200:
                raise RuntimeError(f"R2 LIST HTTP {resp.status_code}: {resp.text[:160]}")
            root = ET.fromstring(resp.content)
            is_truncated = False
            next_token: str | None = None
            for elem in root:
                tag = elem.tag.rsplit("}", 1)[-1]
                if tag == "Contents":
                    item: dict[str, Any] = {"key": "", "size": 0, "last_modified": "", "etag": ""}
                    for child in elem:
                        ctag = child.tag.rsplit("}", 1)[-1]
                        text = (child.text or "").strip()
                        if ctag == "Key":
                            item["key"] = text
                        elif ctag == "Size":
                            item["size"] = int(text) if text.isdigit() else 0
                        elif ctag == "LastModified":
                            item["last_modified"] = text
                        elif ctag == "ETag":
                            item["etag"] = text.strip('"')
                    if item["key"]:
                        results.append(item)
                elif tag == "IsTruncated":
                    is_truncated = (elem.text or "").strip().lower() == "true"
                elif tag == "NextContinuationToken":
                    next_token = (elem.text or "").strip() or None
            if not is_truncated or not next_token:
                break
            continuation = next_token
        return results

    def head_bucket(self) -> bool:
        resp = self._request("HEAD", self._bucket_path())
        if resp.status_code == 200:
            return True
        if resp.status_code == 404:
            return False
        raise RuntimeError(f"R2 HEAD bucket HTTP {resp.status_code}")

    def create_bucket(self) -> bool:
        resp = self._request("PUT", self._bucket_path())
        if resp.status_code in (200, 201):
            return True
        if resp.status_code == 409:
            return False
        raise RuntimeError(f"R2 CREATE bucket HTTP {resp.status_code}: {resp.text[:160]}")

    def put_lifecycle_expiration(
        self,
        prefix: str,
        days: int,
        *,
        audio_prefix: str = "",
        audio_days: int = 0,
    ) -> None:
        rules: list[str] = []
        if days and days > 0:
            clean_prefix = prefix.strip("/")
            if clean_prefix:
                clean_prefix += "/"
            rules.append(
                "<Rule>"
                "<ID>kairo-media-expiration</ID>"
                f"<Filter><Prefix>{clean_prefix}</Prefix></Filter>"
                "<Status>Enabled</Status>"
                f"<Expiration><Days>{max(1, int(days))}</Days></Expiration>"
                "</Rule>"
            )
        if audio_days and audio_days > 0:
            clean_audio_prefix = audio_prefix.strip("/")
            if clean_audio_prefix:
                clean_audio_prefix += "/"
            rules.append(
                "<Rule>"
                "<ID>kairo-audio-expiration</ID>"
                f"<Filter><Prefix>{clean_audio_prefix}</Prefix></Filter>"
                "<Status>Enabled</Status>"
                f"<Expiration><Days>{max(1, int(audio_days))}</Days></Expiration>"
                "</Rule>"
            )
        rules.append(
            "<Rule>"
            "<ID>kairo-abort-multipart</ID>"
            "<Filter><Prefix></Prefix></Filter>"
            "<Status>Enabled</Status>"
            "<AbortIncompleteMultipartUpload><DaysAfterInitiation>1</DaysAfterInitiation></AbortIncompleteMultipartUpload>"
            "</Rule>"
        )
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<LifecycleConfiguration>"
            + "".join(rules)
            + "</LifecycleConfiguration>"
        )
        payload = xml.encode("utf-8")
        md5_b64 = base64.b64encode(hashlib.md5(payload).digest()).decode("ascii")
        resp = self._request(
            "PUT",
            self._bucket_path(),
            query_params={"lifecycle": ""},
            payload=payload,
            extra_headers={"Content-Type": "application/xml", "Content-MD5": md5_b64},
        )
        if resp.status_code not in (200, 201, 204):
            raise RuntimeError(f"R2 lifecycle HTTP {resp.status_code}: {resp.text[:160]}")

    def presign_get_url(self, key: str, *, expires_s: int = 3600) -> str:
        return presign_s3_v4_url(
            endpoint_url=self._endpoint,
            path=self._bucket_path(key),
            access_key_id=self._access_key_id,
            secret_access_key=self._secret_access_key,
            region=self._region,
            expires_s=expires_s,
        )


class LocalDiskMediaStore:
    """L1 RAM + L2 content-addressed disk store used in local dev when R2 is not configured yet."""

    def __init__(
        self,
        ram: MediaStore,
        disk: LocalDiskMediaCache,
        *,
        archive_max_edge: int = 1600,
        archive_quality: int = 82,
        max_upload_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
        audio_prefix: str = "audio",
        max_audio_archive_bytes: int = 6 * 1024 * 1024,
    ) -> None:
        self._ram = ram
        self._disk = disk
        self._archive_max_edge = archive_max_edge
        self._archive_quality = archive_quality
        self._max_upload_bytes = max_upload_bytes
        self._audio_prefix = audio_prefix.strip("/") or "audio"
        self._max_audio_archive_bytes = max(1, int(max_audio_archive_bytes))

    def put(self, raw_bytes: bytes) -> str:
        return self.put_with_meta(raw_bytes).media_id

    def put_with_meta(
        self,
        raw_bytes: bytes,
        *,
        optimize: bool = True,
        ephemeral: bool = False,
        filename: str = "",
        content_type: str = "",
    ) -> MediaRecord:
        record = self._ram.put_with_meta(
            raw_bytes,
            optimize=optimize,
            ephemeral=ephemeral,
            filename=filename,
            content_type=content_type,
            archive_max_edge=self._archive_max_edge,
            archive_quality=self._archive_quality,
            max_upload_bytes=self._max_upload_bytes,
        )
        content_hash = parse_media_id_hash(record.media_id)
        if content_hash and not ephemeral:
            data = self._ram.get(record.media_id)
            if data is not None:
                if self._disk.has(content_hash):
                    record.deduplicated = True
                self._disk.put(content_hash, data)
                record.storage = "disk"
                self._ram.update_meta(record.media_id, record)
        return record

    def persist(self, media_id: str) -> MediaRecord | None:
        rec = self._ram.get_meta(media_id)
        if rec is None:
            return None
        content_hash = parse_media_id_hash(media_id)
        if rec.ephemeral and content_hash:
            data = self._ram.get(media_id)
            if data is not None:
                self._disk.put(content_hash, data)
                rec.ephemeral = False
                rec.storage = "disk"
                self._ram.update_meta(media_id, rec)
        return rec

    def get(self, media_id: str) -> bytes | None:
        data = self._ram.get(media_id)
        if data is not None:
            return data
        content_hash = parse_media_id_hash(media_id)
        if not content_hash:
            return None
        disk_bytes = self._disk.get(content_hash)
        if disk_bytes is not None:
            self._ram.put_cached(media_id, disk_bytes)
        return disk_bytes

    def get_meta(self, media_id: str) -> MediaRecord | None:
        return self._ram.get_meta(media_id)

    def get_url(self, media_id: str, *, expires_s: int = 3600) -> str | None:
        return self._ram.get_url(media_id, expires_s=expires_s)

    def put_audio(
        self,
        audio_bytes: bytes,
        *,
        content_type: str = "audio/wav",
        duration_s: float = 0.0,
        language: str = "en",
        engine: str = "",
    ) -> AudioRecord | None:
        if not audio_bytes or len(audio_bytes) > self._max_audio_archive_bytes:
            return None
        sha256 = hashlib.sha256(audio_bytes).hexdigest()
        ext = extension_for_audio_content_type(content_type)
        audio_id = make_audio_id(sha256)
        r2_key = build_r2_object_key(self._audio_prefix, sha256, ext)
        dedup = self._disk.has(sha256, ext=ext)
        self._disk.put_object(sha256, audio_bytes, ext=ext)
        return AudioRecord(
            audio_id=audio_id,
            sha256=sha256,
            r2_key=r2_key,
            content_type=content_type_for_audio_extension(ext),
            audio_kb=max(1, round(len(audio_bytes) / 1024)),
            duration_s=round(float(duration_s), 2),
            storage="disk",
            url=f"/api/v1/audio/{audio_id}",
            deduplicated=dedup,
        )

    def get_audio(
        self,
        audio_id: str,
        *,
        content_type_hint: str = "",
    ) -> tuple[bytes, str] | None:
        content_hash = parse_audio_id_hash(audio_id)
        if not content_hash:
            return None
        candidates: list[str] = []
        if content_type_hint:
            candidates.append(extension_for_audio_content_type(content_type_hint))
        for ext in AUDIO_EXTENSIONS:
            if ext not in candidates:
                candidates.append(ext)
        for ext in candidates:
            data = self._disk.get_object(content_hash, ext=ext)
            if data is not None:
                return data, content_type_for_audio_extension(ext)
        return None

    def delete_audio(self, audio_id: str) -> bool:
        content_hash = parse_audio_id_hash(audio_id)
        if not content_hash:
            return False
        deleted = False
        for ext in AUDIO_EXTENSIONS:
            if self._disk.delete_object(content_hash, ext=ext):
                deleted = True
        return deleted

    def flush(self, timeout_s: float = 5.0) -> bool:
        return True

    def close(self, timeout_s: float = 5.0) -> None:
        return None

    def sync_local_to_remote(self, *, limit: int = 5000) -> dict[str, Any]:
        return {"synced": False, "reason": "local_disk_only"}

    def backend_info(self) -> dict[str, Any]:
        return {
            "mode": "local_disk",
            "r2_configured": False,
            "r2_healthy": False,
            "ram_cache": self._ram.stats(),
            "disk_cache": self._disk.stats(),
        }


class HybridR2MediaStore:
    """Three-tier image store: L1 RAM LRU/TTL -> optional L2 disk -> L3 Cloudflare R2."""

    def __init__(
        self,
        ram: MediaStore,
        remote: R2ObjectProtocol,
        *,
        disk: LocalDiskMediaCache | None = None,
        bucket: str = "kairo-media",
        prefix: str = "media",
        audio_prefix: str = "audio",
        public_url: str = "",
        sync_write: bool = False,
        defer_live_frames: bool = True,
        archive_max_edge: int = 1600,
        archive_quality: int = 82,
        max_upload_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
        max_audio_archive_bytes: int = 6 * 1024 * 1024,
        max_queue: int = 256,
        max_pending_bytes: int = 24 * 1024 * 1024,
    ) -> None:
        self._ram = ram
        self._remote = remote
        self._disk = disk
        self._bucket = bucket
        self._prefix = prefix.strip("/") or "media"
        self._audio_prefix = audio_prefix.strip("/") or "audio"
        self._public_url = public_url.strip().rstrip("/")
        self._sync_write = bool(sync_write)
        self._defer_live_frames = bool(defer_live_frames)
        self._archive_max_edge = archive_max_edge
        self._archive_quality = archive_quality
        self._max_upload_bytes = max_upload_bytes
        self._max_audio_archive_bytes = max(1, int(max_audio_archive_bytes))
        self._max_pending_bytes = max(1, int(max_pending_bytes))

        self._queue: queue.Queue[tuple[str, bytes, str, str, dict[str, str]] | None] = queue.Queue(maxsize=max_queue)
        self._stats_lock = threading.Lock()
        self._known_lock = threading.Lock()
        self._known_remote_keys: OrderedDict[str, None] = OrderedDict()
        self._pending_bytes = 0
        self._healthy = True
        self._write_errors = 0
        self._read_errors = 0
        self._uploads_ok = 0
        self._audio_uploads_ok = 0
        self._dedup_hits = 0
        self._read_hits_ram = 0
        self._read_hits_disk = 0
        self._read_hits_r2 = 0
        self._last_error = ""
        self._worker: threading.Thread | None = None
        if not self._sync_write:
            self._worker = threading.Thread(target=self._run_writer, name="kairo-r2-writer", daemon=True)
            self._worker.start()

    def _remember_remote_key(self, key: str) -> None:
        with self._known_lock:
            self._known_remote_keys[key] = None
            self._known_remote_keys.move_to_end(key)
            while len(self._known_remote_keys) > _KNOWN_REMOTE_KEYS_MAX:
                self._known_remote_keys.popitem(last=False)

    def _is_known_remote(self, key: str) -> bool:
        with self._known_lock:
            if key in self._known_remote_keys:
                self._known_remote_keys.move_to_end(key)
                return True
            return False

    def _record_ok(self) -> None:
        with self._stats_lock:
            self._healthy = True

    def _record_write_error(self, err: str) -> None:
        with self._stats_lock:
            self._healthy = False
            self._write_errors += 1
            self._last_error = err[:180]

    def _record_read_error(self, err: str) -> None:
        with self._stats_lock:
            self._healthy = False
            self._read_errors += 1
            self._last_error = err[:180]

    def _build_url(self, media_id: str, r2_key: str) -> str:
        if self._public_url and r2_key:
            return f"{self._public_url}/{r2_key}"
        return f"/api/v1/media/{media_id}"

    def _upload_remote(
        self,
        key: str,
        data: bytes,
        content_type: str,
        metadata: dict[str, str],
        *,
        cache_control: str = _DEFAULT_CACHE_CONTROL,
    ) -> dict[str, Any]:
        is_audio = key.startswith(f"{self._audio_prefix}/")
        with trace_span(
            "media",
            "r2_put",
            attributes={"r2_key": key, "size_kb": max(1, round(len(data) / 1024)), "kind": "audio" if is_audio else "image"},
        ) as sp:
            try:
                res = self._remote.put_object(
                    key,
                    data,
                    content_type=content_type,
                    cache_control=cache_control,
                    metadata=metadata,
                    if_none_match="*",
                )
                self._remember_remote_key(key)
                self._record_ok()
                dedup = bool(res.get("deduplicated"))
                with self._stats_lock:
                    if dedup:
                        self._dedup_hits += 1
                    elif is_audio:
                        self._audio_uploads_ok += 1
                    else:
                        self._uploads_ok += 1
                sp.set_attributes(deduplicated=dedup)
                return res
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                self._record_write_error(err)
                sp.set_status("error")
                sp.set_attributes(error=err[:140])
                log_event("media", "r2_write_failed", level=logging.WARNING, r2_key=key, error=err[:160])
                return {"stored": False, "deduplicated": False, "key": key, "error": err[:160]}

    def _run_writer(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                key, data, content_type, cache_control, metadata = item
                with self._stats_lock:
                    self._pending_bytes = max(0, self._pending_bytes - len(data))
                self._upload_remote(key, data, content_type, metadata, cache_control=cache_control)
            finally:
                self._queue.task_done()

    def _enqueue_upload(
        self,
        key: str,
        data: bytes,
        content_type: str,
        metadata: dict[str, str],
        *,
        cache_control: str = _DEFAULT_CACHE_CONTROL,
    ) -> tuple[bool, bool]:
        """Return (scheduled_or_stored, deduplicated)."""
        if self._is_known_remote(key):
            with self._stats_lock:
                self._dedup_hits += 1
            return True, True
        if self._sync_write:
            res = self._upload_remote(key, data, content_type, metadata, cache_control=cache_control)
            return bool(res.get("stored")), bool(res.get("deduplicated"))
        with self._stats_lock:
            if self._pending_bytes + len(data) > self._max_pending_bytes:
                self._write_errors += 1
                self._last_error = "r2_pending_bytes_limit"
                log_event("media", "r2_queue_bytes_full", level=logging.WARNING, r2_key=key)
                return False, False
            self._pending_bytes += len(data)
        try:
            self._queue.put_nowait((key, data, content_type, cache_control, metadata))
            return True, False
        except queue.Full:
            with self._stats_lock:
                self._pending_bytes = max(0, self._pending_bytes - len(data))
                self._write_errors += 1
                self._last_error = "r2_write_queue_full"
            log_event("media", "r2_write_queue_full", level=logging.WARNING, r2_key=key)
            return False, False

    def put(self, raw_bytes: bytes) -> str:
        return self.put_with_meta(raw_bytes).media_id

    def put_with_meta(
        self,
        raw_bytes: bytes,
        *,
        optimize: bool = True,
        ephemeral: bool = False,
        filename: str = "",
        content_type: str = "",
    ) -> MediaRecord:
        record = self._ram.put_with_meta(
            raw_bytes,
            optimize=optimize,
            ephemeral=ephemeral,
            filename=filename,
            content_type=content_type,
            archive_max_edge=self._archive_max_edge,
            archive_quality=self._archive_quality,
            max_upload_bytes=self._max_upload_bytes,
        )
        content_hash = parse_media_id_hash(record.media_id)
        data = self._ram.get(record.media_id)
        if not content_hash or data is None:
            return record

        ext = extension_for_content_type(record.content_type)
        r2_key = build_r2_object_key(self._prefix, content_hash, ext)
        record.r2_key = r2_key
        record.url = self._build_url(record.media_id, r2_key)

        if ephemeral and self._defer_live_frames:
            if self._disk is not None:
                self._disk.put(content_hash, data)
                record.storage = "disk"
            self._ram.update_meta(record.media_id, record)
            return record

        if self._disk is not None:
            self._disk.put(content_hash, data)

        meta = {
            "media-id": record.media_id,
            "width": str(record.width),
            "height": str(record.height),
        }
        scheduled, dedup = self._enqueue_upload(r2_key, data, record.content_type, meta)
        record.deduplicated = dedup
        if scheduled:
            record.storage = "r2"
        elif self._disk is not None:
            record.storage = "disk"
        else:
            record.storage = "memory"
        self._ram.update_meta(record.media_id, record)
        return record

    def persist(self, media_id: str) -> MediaRecord | None:
        """Promote an ephemeral live-camera frame to durable R2 storage once used by inference."""
        rec = self._ram.get_meta(media_id)
        content_hash = parse_media_id_hash(media_id)
        if not content_hash:
            return rec
        r2_key = (rec.r2_key if rec and rec.r2_key else build_r2_object_key(self._prefix, content_hash, "webp"))
        if rec is None:
            rec = MediaRecord(
                media_id=media_id,
                sha256=content_hash,
                r2_key=r2_key,
                content_type="image/webp",
                storage="r2",
                url=self._build_url(media_id, r2_key),
                ephemeral=False,
            )
            return rec

        if rec.ephemeral or rec.storage != "r2":
            data = self.get(media_id)
            if data is not None:
                if self._disk is not None:
                    self._disk.put(content_hash, data)
                scheduled, dedup = self._enqueue_upload(
                    r2_key,
                    data,
                    rec.content_type,
                    {"media-id": media_id, "width": str(rec.width), "height": str(rec.height)},
                )
                rec.r2_key = r2_key
                rec.url = self._build_url(media_id, r2_key)
                rec.ephemeral = False
                rec.deduplicated = dedup
                if scheduled:
                    rec.storage = "r2"
                elif self._disk is not None:
                    rec.storage = "disk"
                self._ram.update_meta(media_id, rec)
        return rec

    def get(self, media_id: str) -> bytes | None:
        data = self._ram.get(media_id)
        if data is not None:
            with self._stats_lock:
                self._read_hits_ram += 1
            return data

        content_hash = parse_media_id_hash(media_id)
        if not content_hash:
            return None

        if self._disk is not None:
            disk_bytes = self._disk.get(content_hash)
            if disk_bytes is not None:
                with self._stats_lock:
                    self._read_hits_disk += 1
                self._ram.put_cached(media_id, disk_bytes)
                return disk_bytes

        r2_key = build_r2_object_key(self._prefix, content_hash, "webp")
        with trace_span("media", "r2_get", attributes={"r2_key": r2_key}) as sp:
            try:
                res = self._remote.get_object(r2_key)
                self._record_ok()
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                self._record_read_error(err)
                sp.set_status("error")
                sp.set_attributes(error=err[:140])
                log_event("media", "r2_read_failed", level=logging.WARNING, r2_key=r2_key, error=err[:160])
                return None
            if res is None:
                sp.set_attributes(hit=False)
                return None
            raw_bytes, headers = res
            self._remember_remote_key(r2_key)
            with self._stats_lock:
                self._read_hits_r2 += 1
            rec = MediaRecord(
                media_id=media_id,
                sha256=content_hash,
                r2_key=r2_key,
                content_type=headers.get("content-type", "image/webp"),
                stored_kb=max(1, round(len(raw_bytes) / 1024)),
                storage="r2",
                url=self._build_url(media_id, r2_key),
            )
            self._ram.put_cached(media_id, raw_bytes, record=rec)
            if self._disk is not None:
                try:
                    self._disk.put(content_hash, raw_bytes)
                except OSError:
                    pass
            sp.set_attributes(hit=True, size_kb=rec.stored_kb)
            return raw_bytes

    def get_meta(self, media_id: str) -> MediaRecord | None:
        return self._ram.get_meta(media_id)

    def get_url(self, media_id: str, *, expires_s: int = 3600) -> str | None:
        if not is_valid_media_id(media_id):
            return None
        content_hash = parse_media_id_hash(media_id)
        if not content_hash:
            return f"/api/v1/media/{media_id}"
        r2_key = build_r2_object_key(self._prefix, content_hash, "webp")
        if self._public_url:
            return f"{self._public_url}/{r2_key}"
        try:
            return self._remote.presign_get_url(r2_key, expires_s=expires_s)
        except Exception:
            return f"/api/v1/media/{media_id}"

    def put_audio(
        self,
        audio_bytes: bytes,
        *,
        content_type: str = "audio/wav",
        duration_s: float = 0.0,
        language: str = "en",
        engine: str = "",
    ) -> AudioRecord | None:
        """Archive voice clip directly to R2 async queue (zero L1 RAM cache, strictly private)."""
        if not audio_bytes:
            return None
        if len(audio_bytes) > self._max_audio_archive_bytes:
            log_event(
                "media",
                "audio_archive_skipped_oversized",
                level=logging.WARNING,
                size_kb=round(len(audio_bytes) / 1024),
                max_kb=round(self._max_audio_archive_bytes / 1024),
            )
            return None
        sha256 = hashlib.sha256(audio_bytes).hexdigest()
        ext = extension_for_audio_content_type(content_type)
        norm_mime = content_type_for_audio_extension(ext)
        audio_id = make_audio_id(sha256)
        r2_key = build_r2_object_key(self._audio_prefix, sha256, ext)

        if self._disk is not None:
            try:
                self._disk.put_object(sha256, audio_bytes, ext=ext)
            except OSError:
                pass

        meta = {
            "audio-id": audio_id,
            "duration-s": f"{float(duration_s):.2f}",
            "language": (language or "en")[:12],
            "engine": (engine or "")[:32],
        }
        scheduled, dedup = self._enqueue_upload(
            r2_key,
            audio_bytes,
            norm_mime,
            meta,
            cache_control=_PRIVATE_CACHE_CONTROL,
        )
        storage: str = "r2" if scheduled else ("disk" if self._disk is not None else "")
        return AudioRecord(
            audio_id=audio_id,
            sha256=sha256,
            r2_key=r2_key,
            content_type=norm_mime,
            audio_kb=max(1, round(len(audio_bytes) / 1024)),
            duration_s=round(float(duration_s), 2),
            storage=storage,  # type: ignore[arg-type]
            url=f"/api/v1/audio/{audio_id}",
            deduplicated=dedup,
        )

    def get_audio(
        self,
        audio_id: str,
        *,
        content_type_hint: str = "",
    ) -> tuple[bytes, str] | None:
        content_hash = parse_audio_id_hash(audio_id)
        if not content_hash:
            return None
        candidates: list[str] = []
        if content_type_hint:
            candidates.append(extension_for_audio_content_type(content_type_hint))
        for ext in AUDIO_EXTENSIONS:
            if ext not in candidates:
                candidates.append(ext)

        if self._disk is not None:
            for ext in candidates:
                disk_bytes = self._disk.get_object(content_hash, ext=ext)
                if disk_bytes is not None:
                    with self._stats_lock:
                        self._read_hits_disk += 1
                    return disk_bytes, content_type_for_audio_extension(ext)

        for ext in candidates:
            key = build_r2_object_key(self._audio_prefix, content_hash, ext)
            try:
                res = self._remote.get_object(key)
                self._record_ok()
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                self._record_read_error(err)
                log_event("media", "r2_audio_read_failed", level=logging.WARNING, r2_key=key, error=err[:160])
                return None
            if res is not None:
                data, headers = res
                self._remember_remote_key(key)
                with self._stats_lock:
                    self._read_hits_r2 += 1
                mime = headers.get("content-type") or content_type_for_audio_extension(ext)
                return data, mime
        return None

    def delete_audio(self, audio_id: str) -> bool:
        content_hash = parse_audio_id_hash(audio_id)
        if not content_hash:
            return False
        deleted = False
        for ext in AUDIO_EXTENSIONS:
            if self._disk is not None and self._disk.delete_object(content_hash, ext=ext):
                deleted = True
            key = build_r2_object_key(self._audio_prefix, content_hash, ext)
            try:
                if self._remote.delete_object(key):
                    deleted = True
                with self._known_lock:
                    self._known_remote_keys.pop(key, None)
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                self._record_write_error(err)
                log_event("media", "r2_audio_delete_failed", level=logging.WARNING, r2_key=key, error=err[:160])
        return deleted

    def flush(self, timeout_s: float = 10.0) -> bool:
        if self._sync_write or self._worker is None:
            return True
        deadline = time.monotonic() + max(0.0, timeout_s)
        while not self._queue.empty() and time.monotonic() < deadline:
            time.sleep(0.02)
        with self._queue.all_tasks_done:
            while self._queue.unfinished_tasks:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._queue.all_tasks_done.wait(timeout=remaining)
        return True

    def close(self, timeout_s: float = 5.0) -> None:
        self.flush(timeout_s=timeout_s)
        if self._worker is not None and self._worker.is_alive():
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            self._worker.join(timeout=max(0.5, timeout_s))

    def sync_local_to_remote(self, *, limit: int = 5000) -> dict[str, Any]:
        if self._disk is None:
            return {"synced": False, "reason": "no_local_disk_cache"}
        uploaded = 0
        audio_uploaded = 0
        deduplicated = 0
        errors = 0
        for content_hash, data in self._disk.iter_objects(limit=limit):
            key = build_r2_object_key(self._prefix, content_hash, "webp")
            res = self._upload_remote(key, data, "image/webp", {"source": "disk-sync"})
            if res.get("stored"):
                if res.get("deduplicated"):
                    deduplicated += 1
                else:
                    uploaded += 1
            else:
                errors += 1
        for content_hash, ext, data in self._disk.iter_objects_by_ext(AUDIO_EXTENSIONS, limit=limit):
            key = build_r2_object_key(self._audio_prefix, content_hash, ext)
            res = self._upload_remote(
                key,
                data,
                content_type_for_audio_extension(ext),
                {"source": "disk-sync"},
                cache_control=_PRIVATE_CACHE_CONTROL,
            )
            if res.get("stored"):
                if res.get("deduplicated"):
                    deduplicated += 1
                else:
                    audio_uploaded += 1
            else:
                errors += 1
        return {
            "synced": True,
            "uploaded": uploaded,
            "audio_uploaded": audio_uploaded,
            "deduplicated": deduplicated,
            "errors": errors,
        }

    def backend_info(self) -> dict[str, Any]:
        with self._stats_lock:
            info: dict[str, Any] = {
                "mode": "r2_hybrid",
                "r2_configured": True,
                "r2_healthy": self._healthy,
                "bucket": self._bucket,
                "prefix": self._prefix,
                "audio_prefix": self._audio_prefix,
                "public_url_configured": bool(self._public_url),
                "sync_write": self._sync_write,
                "defer_live_frames": self._defer_live_frames,
                "pending_uploads": self._queue.qsize(),
                "pending_bytes": self._pending_bytes,
                "uploads_ok": self._uploads_ok,
                "audio_uploads_ok": self._audio_uploads_ok,
                "dedup_hits": self._dedup_hits,
                "write_errors": self._write_errors,
                "read_errors": self._read_errors,
                "read_hits": {
                    "ram": self._read_hits_ram,
                    "disk": self._read_hits_disk,
                    "r2": self._read_hits_r2,
                },
                "last_error": self._last_error,
            }
        info["ram_cache"] = self._ram.stats()
        if self._disk is not None:
            info["disk_cache"] = self._disk.stats()
        return info


def create_media_store(
    settings: Settings,
    *,
    sync_write: bool | None = None,
) -> MediaStore | LocalDiskMediaStore | HybridR2MediaStore:
    """Create the configured media store: Hybrid R2 when configured, else L2 local disk or bounded RAM."""
    ram = MediaStore(
        max_bytes=max(1, settings.kairo_media_ram_cache_mb) * 1024 * 1024,
        max_items=128,
    )
    requested = settings.kairo_media_backend.strip().lower()
    if settings.resolved_media_backend == "r2" and settings.r2_configured:
        client = CloudflareR2Client(
            endpoint_url=settings.resolved_r2_endpoint,
            bucket=settings.cloudflare_r2_bucket,
            access_key_id=settings.cloudflare_r2_access_key_id,
            secret_access_key=settings.cloudflare_r2_secret_access_key,
            region=settings.cloudflare_r2_region,
            timeout_s=settings.kairo_r2_timeout_s,
        )
        disk: LocalDiskMediaCache | None = None
        if settings.resolved_env == "local":
            disk = LocalDiskMediaCache(
                settings.kairo_media_disk_cache_dir,
                max_bytes=max(1, settings.kairo_media_disk_cache_mb) * 1024 * 1024,
            )
        use_sync = settings.kairo_r2_sync_write if sync_write is None else bool(sync_write)
        max_pending = (12 if settings.resolved_env == "production" else 24) * 1024 * 1024
        store = HybridR2MediaStore(
            ram=ram,
            remote=client,
            disk=disk,
            bucket=settings.cloudflare_r2_bucket,
            prefix=settings.kairo_r2_prefix,
            audio_prefix=settings.kairo_r2_audio_prefix,
            public_url=settings.resolved_r2_public_url,
            sync_write=use_sync,
            defer_live_frames=settings.kairo_r2_defer_live_frames,
            archive_max_edge=settings.kairo_media_archive_max_edge,
            archive_quality=settings.kairo_media_archive_quality,
            max_upload_bytes=max(1, settings.kairo_media_max_upload_mb) * 1024 * 1024,
            max_audio_archive_bytes=max(1, settings.kairo_audio_max_archive_mb) * 1024 * 1024,
            max_pending_bytes=max_pending,
        )
        log_event(
            "media",
            "store_initialized",
            mode="r2_hybrid",
            bucket=settings.cloudflare_r2_bucket,
            prefix=settings.kairo_r2_prefix,
            audio_prefix=settings.kairo_r2_audio_prefix,
            sync_write=use_sync,
            defer_live_frames=settings.kairo_r2_defer_live_frames,
            disk_cache=disk is not None,
        )
        return store

    if requested == "r2" and not settings.r2_configured:
        log_event(
            "media",
            "r2_not_configured_fallback_local",
            level=logging.WARNING,
            reason="Missing CLOUDFLARE_R2_ACCESS_KEY_ID, CLOUDFLARE_R2_SECRET_ACCESS_KEY, or endpoint",
        )

    if settings.resolved_env == "local":
        disk = LocalDiskMediaCache(
            settings.kairo_media_disk_cache_dir,
            max_bytes=max(1, settings.kairo_media_disk_cache_mb) * 1024 * 1024,
        )
        log_event("media", "store_initialized", mode="local_disk", disk_dir=str(disk.root_dir))
        return LocalDiskMediaStore(
            ram=ram,
            disk=disk,
            archive_max_edge=settings.kairo_media_archive_max_edge,
            archive_quality=settings.kairo_media_archive_quality,
            max_upload_bytes=max(1, settings.kairo_media_max_upload_mb) * 1024 * 1024,
            audio_prefix=settings.kairo_r2_audio_prefix,
            max_audio_archive_bytes=max(1, settings.kairo_audio_max_archive_mb) * 1024 * 1024,
        )

    log_event("media", "store_initialized", mode="memory", max_mb=settings.kairo_media_ram_cache_mb)
    return ram
