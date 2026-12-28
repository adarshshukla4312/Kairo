"""Vertical-slice tests for WebP optimization, bounded LRU caches, pure-Python SigV4 R2 client, and API."""
from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from app.baselines.runners import BaselineRunner
from app.config import Settings
from app.contracts import ControlPlaneSignals, EmbeddingGateScores, InputMode
from app.engine.orchestrator import KairoOrchestrator
from app.main import create_app
from app.media.compress import (
    clear_vlm_cache_for_tests,
    compress_image_for_vlm,
    detect_image_content_type,
    optimize_image_for_storage,
)
from app.media.r2_store import (
    HybridR2MediaStore,
    presign_s3_v4_url,
    sign_s3_v4_headers,
)
from app.media.store import LocalDiskMediaCache, MediaStore, is_valid_media_id, parse_media_id_hash
from app.telemetry.logging import redact_dict
from app.telemetry.store import TraceStore
from fastapi.testclient import TestClient
from PIL import Image
from tests.test_orchestrator import FakeGateBundle, FakePromptGuard, FakeProviderHub


class FakeR2Client:
    """In-memory S3/R2 fake supporting conditional If-None-Match writes and fault injection."""

    def __init__(self, *, fail_puts: bool = False, fail_gets: bool = False) -> None:
        self.objects: dict[str, tuple[bytes, dict[str, str]]] = {}
        self.put_calls = 0
        self.get_calls = 0
        self.fail_puts = fail_puts
        self.fail_gets = fail_gets

    def put_object(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str = "image/webp",
        cache_control: str = "public, max-age=31536000, immutable",
        metadata: dict[str, str] | None = None,
        if_none_match: str | None = "*",
    ) -> dict[str, Any]:
        self.put_calls += 1
        if self.fail_puts:
            raise RuntimeError("simulated R2 write outage")
        if if_none_match == "*" and key in self.objects:
            return {"stored": True, "deduplicated": True, "key": key, "etag": ""}
        headers = {
            "content-type": content_type,
            "cache-control": cache_control,
            **{f"x-amz-meta-{k}": v for k, v in (metadata or {}).items()},
        }
        self.objects[key] = (data, headers)
        return {"stored": True, "deduplicated": False, "key": key, "etag": "etag123"}

    def get_object(self, key: str) -> tuple[bytes, dict[str, str]] | None:
        self.get_calls += 1
        if self.fail_gets:
            raise RuntimeError("simulated R2 read outage")
        return self.objects.get(key)

    def head_object(self, key: str) -> dict[str, str] | None:
        item = self.objects.get(key)
        return dict(item[1]) if item else None

    def delete_object(self, key: str) -> bool:
        return self.objects.pop(key, None) is not None

    def head_bucket(self) -> bool:
        return True

    def create_bucket(self) -> bool:
        return True

    def presign_get_url(self, key: str, *, expires_s: int = 3600) -> str:
        return f"https://fake.r2.cloudflarestorage.com/kairo-media/{key}?X-Amz-Expires={expires_s}&X-Amz-Signature=deadbeef"


def _make_png(width: int = 1800, height: int = 1200, mode: str = "RGB", color: Any = (24, 64, 180)) -> bytes:
    img = Image.new(mode, (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_sigv4_headers_aws_vector_and_presign() -> None:
    # Official AWS SigV4 GET example (examplebucket / us-east-1 / s3).
    now = datetime(2013, 5, 24, 0, 0, 0, tzinfo=timezone.utc)
    headers = sign_s3_v4_headers(
        method="GET",
        endpoint_url="https://examplebucket.s3.amazonaws.com",
        path="/test.txt",
        payload=b"",
        access_key_id="AKIAIOSFODNN7EXAMPLE",
        secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        region="us-east-1",
        service="s3",
        extra_headers={"Range": "bytes=0-9"},
        now=now,
    )
    assert "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41" in headers["Authorization"]
    assert "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date" in headers["Authorization"]

    # Conditional write header MUST be included in SignedHeaders for R2.
    put_headers = sign_s3_v4_headers(
        method="PUT",
        endpoint_url="https://acct.r2.cloudflarestorage.com",
        path="/kairo-media/media/ab/test.webp",
        payload=b"webpdata",
        access_key_id="KEY123",
        secret_access_key="SECRET456",
        region="auto",
        extra_headers={
            "Content-Type": "image/webp",
            "Cache-Control": "public, max-age=31536000, immutable",
            "If-None-Match": "*",
        },
        now=now,
    )
    assert "if-none-match" in put_headers["Authorization"]
    assert "cache-control" in put_headers["Authorization"]
    assert "content-type" in put_headers["Authorization"]

    presigned = presign_s3_v4_url(
        endpoint_url="https://acct.r2.cloudflarestorage.com",
        path="/kairo-media/media/ab/test.webp",
        access_key_id="KEY123",
        secret_access_key="SECRET456",
        region="auto",
        expires_s=900,
        now=now,
    )
    assert "X-Amz-Algorithm=AWS4-HMAC-SHA256" in presigned
    assert "X-Amz-Expires=900" in presigned
    assert "X-Amz-Signature=" in presigned


def test_optimize_image_for_storage_and_guards() -> None:
    # 1. Oversized RGB PNG -> downscaled WebP with smaller size
    raw_big = _make_png(2000, 1000)
    webp_bytes, meta = optimize_image_for_storage(raw_big, max_edge=1600, quality=82)
    assert detect_image_content_type(webp_bytes) == "image/webp"
    assert meta["width"] == 1600
    assert meta["height"] == 800
    assert len(webp_bytes) < len(raw_big)
    assert meta["saved_pct"] > 0

    # 2. Transparent RGBA PNG composites cleanly onto white background
    raw_alpha = _make_png(200, 200, mode="RGBA", color=(0, 0, 0, 0))
    webp_alpha, _ = optimize_image_for_storage(raw_alpha)
    with Image.open(io.BytesIO(webp_alpha)) as out_img:
        r, g, b = out_img.convert("RGB").getpixel((10, 10))
        assert (r, g, b) == (255, 255, 255)

    # 3. Corrupt / empty / oversized guards
    with pytest.raises(ValueError):
        optimize_image_for_storage(b"")
    with pytest.raises(ValueError):
        optimize_image_for_storage(b"not an image")
    with pytest.raises(OverflowError):
        optimize_image_for_storage(raw_alpha, max_bytes=10)


def test_vlm_compression_cache_and_bounded_ram_lru() -> None:
    clear_vlm_cache_for_tests()
    raw = _make_png(900, 600)
    uri1, meta1 = compress_image_for_vlm(raw, "small_vision_text")
    uri2, meta2 = compress_image_for_vlm(raw, "small_vision_text")
    assert uri1 == uri2
    assert meta1 == meta2
    assert uri1.startswith("data:image/webp;base64,")

    store = MediaStore(ttl_seconds=60.0, max_bytes=1024, max_items=2)
    id1 = store.put(b"a" * 400)
    id2 = store.put(b"b" * 400)
    assert store.get(id1) is not None  # refresh id1 as MRU
    id3 = store.put(b"c" * 400)  # evicts id2 (LRU), keeps id1 and id3
    assert store.get(id2) is None
    assert store.get(id1) is not None
    assert store.get(id3) is not None


def test_upload_prewarm_hits_vlm_cache_with_archival_sha256() -> None:
    import hashlib

    from app.media.compress import _VLM_CACHE
    from app.telemetry.tracing import RunSpanRecorder, ctx_span_recorder

    clear_vlm_cache_for_tests()
    raw_big = _make_png(1800, 1200, color=(40, 100, 200))
    raw_key = (hashlib.sha256(raw_big).hexdigest()[:24], "large_vision_hq")

    # 1. Non-ephemeral optimize warms _VLM_CACHE keyed by archival WebP SHA-256 (NOT raw bytes hash)
    webp_bytes, meta = optimize_image_for_storage(raw_big, max_edge=1600, quality=82, prewarm_vlm=True)
    arch_key = (meta["sha256"][:24], "large_vision_hq")
    assert arch_key in _VLM_CACHE
    assert raw_key not in _VLM_CACHE

    recorder = RunSpanRecorder(trace_id="tr_prewarm_hit")
    tok = ctx_span_recorder.set(recorder)
    try:
        uri, vlm_meta = compress_image_for_vlm(webp_bytes, "large_vision_hq")
    finally:
        ctx_span_recorder.reset(tok)
    assert uri.startswith("data:image/webp;base64,")
    assert vlm_meta["raw_kb"] == max(1, round(len(webp_bytes) / 1024))
    assert recorder.spans()[-1].attributes["cache_hit"] is True

    # 2. Ephemeral live camera frame skips pre-warming to avoid LRU thrashing
    clear_vlm_cache_for_tests()
    store = MediaStore(max_bytes=5 * 1024 * 1024, max_items=32)
    eph_rec = store.put_with_meta(raw_big, ephemeral=True)
    assert (eph_rec.sha256[:24], "large_vision_hq") not in _VLM_CACHE

    # 3. Normal upload warms cache under archival SHA-256
    norm_rec = store.put_with_meta(raw_big, ephemeral=False)
    assert (norm_rec.sha256[:24], "large_vision_hq") in _VLM_CACHE


def test_hybrid_r2_dedup_deferred_live_frame_cold_read_and_outage(tmp_path: Path) -> None:
    fake_r2 = FakeR2Client()
    disk = LocalDiskMediaCache(tmp_path / "disk_cache", max_bytes=10 * 1024 * 1024)
    ram = MediaStore(max_bytes=5 * 1024 * 1024, max_items=32)
    store = HybridR2MediaStore(
        ram=ram,
        remote=fake_r2,
        disk=disk,
        bucket="kairo-media",
        prefix="media",
        sync_write=True,
        defer_live_frames=True,
    )

    raw = _make_png(1200, 900, color=(20, 120, 200))

    # 1. Standard upload writes to R2 once
    rec1 = store.put_with_meta(raw, ephemeral=False)
    assert rec1.storage == "r2"
    assert rec1.deduplicated is False
    assert fake_r2.put_calls == 1
    assert parse_media_id_hash(rec1.media_id) is not None

    # 2. Duplicate upload hits known-key cache -> 0 extra R2 PUT calls
    rec2 = store.put_with_meta(raw, ephemeral=False)
    assert rec2.media_id != rec1.media_id  # unique ID per upload
    assert rec2.r2_key == rec1.r2_key  # same R2 object
    assert rec2.deduplicated is True
    assert fake_r2.put_calls == 1

    # 3. Simulated cold server instance hits HTTP 412 dedup cleanly
    cold_store = HybridR2MediaStore(
        ram=MediaStore(max_bytes=5 * 1024 * 1024),
        remote=fake_r2,
        disk=None,
        bucket="kairo-media",
        prefix="media",
        sync_write=True,
    )
    rec3 = cold_store.put_with_meta(raw, ephemeral=False)
    assert rec3.deduplicated is True
    assert fake_r2.put_calls == 2
    assert cold_store.backend_info()["dedup_hits"] == 1

    # 4. Cold cross-instance read fetches from R2 and repopulates L1 RAM
    fresh_reader = HybridR2MediaStore(
        ram=MediaStore(max_bytes=5 * 1024 * 1024),
        remote=fake_r2,
        disk=None,
        bucket="kairo-media",
        prefix="media",
        sync_write=True,
    )
    fetched = fresh_reader.get(rec1.media_id)
    assert fetched is not None
    assert detect_image_content_type(fetched) == "image/webp"
    assert fake_r2.get_calls == 1
    # Second read hits L1 RAM
    assert fresh_reader.get(rec1.media_id) == fetched
    assert fake_r2.get_calls == 1

    # 5. Deferred live camera frame skips R2 until persist() is called
    raw_frame = _make_png(640, 480, color=(180, 40, 40))
    puts_before = fake_r2.put_calls
    ephemeral_rec = store.put_with_meta(raw_frame, ephemeral=True)
    assert ephemeral_rec.ephemeral is True
    assert fake_r2.put_calls == puts_before  # no R2 write for preview frame
    persisted_rec = store.persist(ephemeral_rec.media_id)
    assert persisted_rec is not None
    assert persisted_rec.storage == "r2"
    assert persisted_rec.ephemeral is False
    assert fake_r2.put_calls == puts_before + 1

    # 6. Local disk backfill sync
    sync_r2 = FakeR2Client()
    sync_store = HybridR2MediaStore(
        ram=MediaStore(),
        remote=sync_r2,
        disk=disk,
        sync_write=True,
    )
    sync_res = sync_store.sync_local_to_remote()
    assert sync_res["synced"] is True
    assert sync_res["uploaded"] == 2
    assert sync_res["errors"] == 0

    # 7. Outage resilience (never raises)
    broken_r2 = FakeR2Client(fail_puts=True, fail_gets=True)
    outage_store = HybridR2MediaStore(ram=MediaStore(), remote=broken_r2, sync_write=True)
    out_rec = outage_store.put_with_meta(raw_frame)
    assert out_rec.storage == "memory"
    assert outage_store.backend_info()["r2_healthy"] is False
    assert outage_store.get("img_" + "0" * 32 + "_aaaaaa") is None


def test_r2_secret_redaction() -> None:
    scrubbed = redact_dict(
        {
            "cloudflare_r2_access_key_id": "R2KEYSECRET",
            "cloudflare_r2_secret_access_key": "R2SUPERSECRET",
            "header": "AWS4-HMAC-SHA256 Credential=abc/20261225/auto/s3/aws4_request, Signature=deadbeef",
            "signed_url": "https://acct.r2.cloudflarestorage.com/b/k?X-Amz-Credential=abc&X-Amz-Signature=1234abcd",
            "prompt_tokens": 120,
        }
    )
    assert scrubbed["cloudflare_r2_access_key_id"] == "[REDACTED]"
    assert scrubbed["cloudflare_r2_secret_access_key"] == "[REDACTED]"
    assert "deadbeef" not in scrubbed["header"]
    assert "1234abcd" not in scrubbed["signed_url"]
    assert scrubbed["prompt_tokens"] == 120


def test_api_media_upload_get_infer_and_sync(tmp_path: Path) -> None:
    fake_r2 = FakeR2Client()
    disk = LocalDiskMediaCache(tmp_path / "media_disk")
    media = HybridR2MediaStore(
        ram=MediaStore(),
        remote=fake_r2,
        disk=disk,
        bucket="kairo-media",
        prefix="media",
        sync_write=True,
        defer_live_frames=True,
    )
    hub = FakeProviderHub(
        signals=ControlPlaneSignals(needs_camera=0.92, vision_route="small_vision", complexity_score=0.25),
        groq_replies={"qwen/qwen3.8-27b:primary": ("A blue square.", "stop")},
    )
    guard = FakePromptGuard()
    gates = FakeGateBundle(EmbeddingGateScores(gates_loaded=True))
    store = TraceStore(tmp_path / "traces.db")
    cfg = Settings(kairo_env="local", kairo_media_max_upload_mb=1)
    orch = KairoOrchestrator(hub=hub, guard=guard, gates=gates, media_store=media, settings=cfg)
    app = create_app(
        settings=cfg,
        orchestrator=orch,
        baselines=BaselineRunner(hub=hub, guard=guard),
        trace_store=store,
        media_store=media,
        hub=hub,
        gates=gates,
    )
    client = TestClient(app)

    # Health reports media_backend
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["media_backend"]["mode"] == "r2_hybrid"

    # Upload ephemeral live frame -> stays off R2 until inference promotes it
    raw_png = _make_png(1000, 800, color=(0, 7, 205))
    r_up = client.post(
        "/api/v1/media/upload",
        files={"file": ("frame.png", raw_png, "image/png")},
        data={"ephemeral": "true"},
    )
    assert r_up.status_code == 200
    up_body = r_up.json()
    media_id = up_body["media_id"]
    assert is_valid_media_id(media_id)
    assert up_body["content_type"] == "image/webp"
    assert up_body["r2_key"].startswith("media/")
    assert fake_r2.put_calls == 0

    # Inference uses ephemeral frame -> promotes to R2 and records media_assets on trace
    r_inf = client.post(
        "/api/v1/infer",
        json={
            "query": "What is in this image?",
            "input_mode": InputMode.VOICE_VIDEO.value,
            "media_id": media_id,
            "has_captured_frame": True,
            "explicit_image_upload": True,
        },
    )
    assert r_inf.status_code == 200
    trace_body = r_inf.json()
    assert trace_body["plan"] == "P_VISION_SMALL"
    assert len(trace_body["media_assets"]) == 1
    assert trace_body["media_assets"][0]["storage"] == "r2"
    assert fake_r2.put_calls == 1

    # GET /media/{id} returns WebP + immutable cache + ETag + 304 support
    r_get = client.get(f"/api/v1/media/{media_id}")
    assert r_get.status_code == 200
    assert r_get.headers["content-type"] == "image/webp"
    assert "immutable" in r_get.headers["cache-control"]
    etag = r_get.headers["etag"]

    r_304 = client.get(f"/api/v1/media/{media_id}", headers={"If-None-Match": etag})
    assert r_304.status_code == 304

    # Redirect mode returns 307 presigned URL
    r_redir = client.get(f"/api/v1/media/{media_id}?redirect=true", follow_redirects=False)
    assert r_redir.status_code == 307
    assert "X-Amz-Signature=" in r_redir.headers["location"]

    # Validation: bad ID, missing ID, corrupt upload, oversized upload
    assert client.get("/api/v1/media/not-valid-id!").status_code == 400
    assert client.get("/api/v1/media/img_" + "f" * 32 + "_123456").status_code == 404
    assert client.post("/api/v1/media/upload", files={"file": ("bad.png", b"junk", "image/png")}).status_code == 400
    assert client.post("/api/v1/media/upload", files={"file": ("huge.png", b"x" * (2 * 1024 * 1024), "image/png")}).status_code == 413

    # Sync endpoint succeeds
    r_sync = client.post("/api/v1/media/sync")
    assert r_sync.status_code == 200
    assert r_sync.json()["synced"] is True


def test_r2_audio_archival_zero_ram_cache_privacy_and_api(tmp_path: Path) -> None:
    import numpy as np
    from app.media.store import is_valid_audio_id
    from tests.test_stt import FakeSTTHub, _make_wav, _speech_burst

    fake_r2 = FakeR2Client()
    disk = LocalDiskMediaCache(tmp_path / "audio_disk")
    ram = MediaStore(max_bytes=5 * 1024 * 1024, max_items=32)
    media = HybridR2MediaStore(
        ram=ram,
        remote=fake_r2,
        disk=disk,
        bucket="kairo-media",
        prefix="media",
        audio_prefix="audio",
        public_url="https://cdn.example.com",
        sync_write=True,
        max_audio_archive_bytes=512 * 1024,
    )

    speech_wav = _make_wav(_speech_burst(speech_s=0.6), sample_rate=16_000)

    # 1. Unit level: put_audio uses zero L1 RAM cache, private Cache-Control, never exposes public CDN URL
    rec = media.put_audio(speech_wav, content_type="audio/wav", duration_s=0.6, language="en", engine="groq_whisper_turbo")
    assert rec is not None
    assert is_valid_audio_id(rec.audio_id)
    assert rec.storage == "r2"
    assert rec.r2_key.startswith("audio/")
    assert rec.url == f"/api/v1/audio/{rec.audio_id}"
    assert "cdn.example.com" not in rec.url
    assert ram.stats()["items"] == 0
    _, obj_headers = fake_r2.objects[rec.r2_key]
    assert "private" in obj_headers["cache-control"]

    # Oversized audio is skipped gracefully
    assert media.put_audio(b"x" * (600 * 1024), content_type="audio/wav") is None

    # Deduplication skips second PUT
    puts_before = fake_r2.put_calls
    rec_dup = media.put_audio(speech_wav, content_type="audio/wav", duration_s=0.6)
    assert rec_dup is not None and rec_dup.deduplicated is True
    assert fake_r2.put_calls == puts_before

    # Disk backfill sync includes audio objects
    sync_r2 = FakeR2Client()
    sync_store = HybridR2MediaStore(ram=MediaStore(), remote=sync_r2, disk=disk, sync_write=True)
    sync_res = sync_store.sync_local_to_remote()
    assert sync_res["synced"] is True
    assert sync_res["audio_uploaded"] == 1
    assert sync_res["errors"] == 0

    # 2. FastAPI end-to-end: /audio/transcribe, GET/DELETE /audio/{id}, silence skip, redaction gate
    stt_hub = FakeSTTHub(
        turbo_resp={
            "language": "en",
            "duration": 0.6,
            "text": "Test audio archival.",
            "segments": [{"text": "Test audio archival.", "avg_logprob": -0.1, "no_speech_prob": 0.01, "compression_ratio": 1.0}],
        }
    )
    cfg = Settings(kairo_env="local", kairo_save_audio=True, kairo_log_redact_content=False)
    guard = FakePromptGuard()
    gates = FakeGateBundle(EmbeddingGateScores(gates_loaded=True))
    store = TraceStore(tmp_path / "audio_traces.db")
    orch = KairoOrchestrator(hub=stt_hub, guard=guard, gates=gates, media_store=media, settings=cfg)  # type: ignore[arg-type]
    app = create_app(
        settings=cfg,
        orchestrator=orch,
        baselines=BaselineRunner(hub=stt_hub, guard=guard),  # type: ignore[arg-type]
        trace_store=store,
        media_store=media,
        hub=stt_hub,
        gates=gates,
    )
    client = TestClient(app)

    # Silence WAV -> local_silence_gate, zero R2 uploads
    silent_wav = _make_wav(np.zeros(16_000, dtype=np.float32))
    puts_before_silence = fake_r2.put_calls
    r_sil = client.post("/api/v1/audio/transcribe", files={"file": ("silent.wav", silent_wav, "audio/wav")})
    assert r_sil.status_code == 200
    assert r_sil.json()["stt"]["audio_id"] == ""
    assert fake_r2.put_calls == puts_before_silence

    # Real speech WAV -> archived privately & linked in STTTelemetry
    r_sp = client.post("/api/v1/audio/transcribe", files={"file": ("clip.wav", speech_wav, "audio/wav")})
    assert r_sp.status_code == 200
    stt_body = r_sp.json()["stt"]
    audio_id = stt_body["audio_id"]
    assert is_valid_audio_id(audio_id)
    assert stt_body["audio_storage"] == "r2"
    assert stt_body["audio_url"] == f"/api/v1/audio/{audio_id}"

    # GET /audio/{id} returns WAV + private immutable cache + 304 ETag
    r_get = client.get(f"/api/v1/audio/{audio_id}")
    assert r_get.status_code == 200
    assert r_get.headers["content-type"] == "audio/wav"
    assert "private" in r_get.headers["cache-control"]
    assert client.get(f"/api/v1/audio/{audio_id}", headers={"If-None-Match": r_get.headers["etag"]}).status_code == 304
    assert client.get("/api/v1/audio/bad-id!").status_code == 400

    # DELETE /audio/{id} removes clip from disk & R2
    r_del = client.delete(f"/api/v1/audio/{audio_id}")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True
    assert client.get(f"/api/v1/audio/{audio_id}").status_code == 404

    # Redaction mode disables audio archival automatically
    cfg_redact = Settings(kairo_env="local", kairo_save_audio=True, kairo_log_redact_content=True)
    app_redact = create_app(
        settings=cfg_redact,
        orchestrator=orch,
        baselines=BaselineRunner(hub=stt_hub, guard=guard),  # type: ignore[arg-type]
        trace_store=store,
        media_store=media,
        hub=stt_hub,
        gates=gates,
    )
    client_redact = TestClient(app_redact)
    r_red = client_redact.post("/api/v1/audio/transcribe", files={"file": ("clip.wav", speech_wav, "audio/wav")})
    assert r_red.status_code == 200
    assert r_red.json()["stt"]["audio_id"] == ""

