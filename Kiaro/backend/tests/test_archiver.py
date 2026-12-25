"""Vertical-slice tests for SNH agent-readable archiving, verify-before-prune, and D1->R2 spillover."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from app.config import Settings
from app.contracts import BaselineSnapshot, ComponentEvent, EmbeddingGateScores, InferRequest
from app.engine.orchestrator import KairoOrchestrator
from app.telemetry import archiver
from app.telemetry.archiver import assert_within_snh_root, get_cloud_usage, run_archive_pipeline
from app.telemetry.d1_store import CloudflareD1TraceStore
from app.telemetry.store import TraceStore
from tests.test_d1_store import FakeD1Client
from tests.test_orchestrator import FakeGateBundle, FakePromptGuard, FakeProviderHub


class ArchivableFakeD1(FakeD1Client):
    def __init__(self, *, file_size: int = 1024 * 1024) -> None:
        super().__init__()
        self.file_size = file_size

    def get_database_info(self) -> dict[str, Any]:
        return {"name": "kairo-telemetry", "file_size": self.file_size, "num_tables": 4}


class ArchivableFakeR2:
    def __init__(self, *, fail_puts: bool = False) -> None:
        self.objects: dict[str, tuple[bytes, dict[str, str]]] = {}
        self.fail_puts = fail_puts
        self.delete_calls = 0

    def put_object(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
        cache_control: str = "",
        metadata: dict[str, str] | None = None,
        if_none_match: str | None = "*",
    ) -> dict[str, Any]:
        if self.fail_puts:
            raise RuntimeError("simulated R2 outage")
        if if_none_match == "*" and key in self.objects:
            return {"stored": True, "deduplicated": True, "key": key, "etag": ""}
        self.objects[key] = (data, {"content-type": content_type, "cache-control": cache_control})
        return {"stored": True, "deduplicated": False, "key": key, "etag": "etag"}

    def get_object(self, key: str) -> tuple[bytes, dict[str, str]] | None:
        return self.objects.get(key)

    def head_object(self, key: str) -> dict[str, str] | None:
        item = self.objects.get(key)
        return dict(item[1]) if item else None

    def delete_object(self, key: str) -> bool:
        self.delete_calls += 1
        return self.objects.pop(key, None) is not None

    def list_objects(self, prefix: str = "", *, max_keys: int = 1000) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for k, (data, _) in sorted(self.objects.items()):
            if prefix and not k.startswith(prefix):
                continue
            out.append({"key": k, "size": len(data), "last_modified": "2026-12-25T18:00:00Z", "etag": "etag"})
        return out

    def head_bucket(self) -> bool:
        return True

    def create_bucket(self) -> bool:
        return True

    def presign_get_url(self, key: str, *, expires_s: int = 3600) -> str:
        return f"https://fake/{key}"


def _make_trace(created_at: str, query: str = "Test query"):
    hub = FakeProviderHub(groq_replies={"qwen/qwen3.8-27b": ("Answer.", "stop")})
    orch = KairoOrchestrator(
        hub=hub,
        guard=FakePromptGuard(),
        gates=FakeGateBundle(EmbeddingGateScores(p_simple=0.95, simple_passed=True, gates_loaded=True)),
        settings=Settings(kairo_env="local", kairo_run_tag="arch"),
    )
    tr = orch.run(InferRequest(query=query))
    tr.created_at = created_at
    return tr


def test_assert_within_snh_root_rejects_outside_paths(tmp_path: Path) -> None:
    snh = tmp_path / "SNH"
    snh.mkdir()
    assert assert_within_snh_root(snh / "archives", snh_root=snh) == (snh / "archives").resolve()
    with pytest.raises(ValueError):
        assert_within_snh_root(tmp_path / "outside_archives", snh_root=snh)


def test_archive_extracts_agent_readable_layout_merges_spillover_and_prunes_surgically(tmp_path: Path) -> None:
    snh = tmp_path / "SNH"
    out_dir = snh / "archives"
    snh.mkdir()
    cfg = Settings(kairo_env="local", kairo_archive_dir=out_dir)

    d1 = ArchivableFakeD1(file_size=12 * 1024 * 1024)
    r2 = ArchivableFakeR2()
    d1_store = CloudflareD1TraceStore(d1, max_rows=0, spillover_client=r2)

    # Seed pre-cutoff rows + baseline + post-cutoff row
    tr_old = _make_trace("2026-12-20T10:00:00+00:00", "Old query")
    tr_post = _make_trace("2026-12-26T10:00:00+00:00", "Post-cutoff query")
    d1_store.save(tr_old)
    d1_store.save(tr_post)
    d1_store.save_event(
        ComponentEvent(
            event_id="ev_old",
            created_at="2026-12-20T10:01:00+00:00",
            environment="production",
            component="stt",
            operation="transcribe_api",
            status="ok",
            duration_ms=42.0,
        )
    )
    d1_store.save_baseline(
        BaselineSnapshot(
            baseline_id="bl_keep",
            name="keep_me",
            created_at="2026-12-20T10:02:00+00:00",
            environment="production",
            n_traces=1,
        )
    )

    # Seed an emergency spillover trace in R2 (simulating earlier mid-week overflow)
    tr_spilled = _make_trace("2026-12-18T08:00:00+00:00", "Spilled query")
    d1_store.save(tr_spilled)
    spill_res = d1_store.spillover_oldest_to_r2(trace_batch=1, event_batch=0)
    assert spill_res["spilled"] is True
    assert d1_store.get(tr_spilled.trace_id) is None  # removed from live D1 after R2 write

    # Seed R2 image + audio + healthcheck object
    r2.put_object("media/aa/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.webp", b"RIFF....WEBPfake", content_type="image/webp")
    r2.put_object("audio/bb/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.wav", b"RIFF....WAVEfake", content_type="audio/wav")
    r2.put_object("_healthcheck/ignore.webp", b"ignore")

    cutoff = "2026-12-25T23:59:59+00:00"
    res = run_archive_pipeline(
        cfg,
        out_dir=out_dir,
        snh_root=snh,
        d1_client=d1,
        r2_client=r2,
        prune=True,
        force=True,
        cutoff_override=cutoff,
    )
    assert res["skipped"] is False
    snap_dir = Path(res["archive_dir"])

    # Uncompressed agent-readable files exist; zero zip files
    assert not list(snap_dir.rglob("*.zip"))
    assert (out_dir / "INDEX.md").is_file()
    assert (out_dir / "index.json").is_file()
    assert (snap_dir / "SUMMARY.md").is_file()
    assert (snap_dir / "manifest.json").is_file()
    assert (snap_dir / "d1" / "traces.jsonl").is_file()
    assert (snap_dir / "d1" / "spans.jsonl").is_file()
    assert (snap_dir / "d1" / "events.jsonl").is_file()
    assert (snap_dir / "d1" / "baselines.jsonl").is_file()
    assert (snap_dir / "r2" / "media" / "aa" / "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.webp").read_bytes() == b"RIFF....WEBPfake"
    assert (snap_dir / "r2" / "audio" / "bb" / "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.wav").read_bytes() == b"RIFF....WAVEfake"

    # Merged archive.sqlite contains BOTH live pre-cutoff AND spilled trace, queryable via TraceStore
    sqlite_store = TraceStore(snap_dir / "d1" / "archive.sqlite")
    assert sqlite_store.get(tr_old.trace_id) is not None
    assert sqlite_store.get(tr_spilled.trace_id) is not None
    assert sqlite_store.get(tr_post.trace_id) is None
    assert sqlite_store.get_baseline("bl_keep") is not None

    # Surgical prune removed ONLY pre-cutoff live rows & archived R2 files (kept post-cutoff + baseline)
    assert d1_store.get(tr_old.trace_id) is None
    assert d1_store.get(tr_post.trace_id) is not None
    assert d1_store.get_baseline("bl_keep") is not None
    assert len(d1_store.list_events(limit=10)) == 0
    assert "media/aa/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.webp" not in r2.objects
    assert "audio/bb/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.wav" not in r2.objects
    assert spill_res["r2_key"] not in r2.objects
    assert "_healthcheck/ignore.webp" in r2.objects

    # Verify JSONL line integrity
    trace_lines = [json.loads(line) for line in (snap_dir / "d1" / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["trace_id"] for r in trace_lines} == {tr_old.trace_id, tr_spilled.trace_id}


def test_verification_failure_aborts_before_any_pruning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snh = tmp_path / "SNH"
    out_dir = snh / "archives"
    snh.mkdir()
    cfg = Settings(kairo_env="local", kairo_archive_dir=out_dir)

    d1 = ArchivableFakeD1()
    r2 = ArchivableFakeR2()
    d1_store = CloudflareD1TraceStore(d1, max_rows=0)
    tr = _make_trace("2026-12-20T10:00:00+00:00")
    d1_store.save(tr)
    r2.put_object("media/cc/cccccccccccccccccccccccccccccccc.webp", b"imgbytes")

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("simulated verification corruption")

    monkeypatch.setattr(archiver, "_verify_staged_archive", _boom)

    with pytest.raises(RuntimeError, match="simulated verification corruption"):
        run_archive_pipeline(cfg, out_dir=out_dir, snh_root=snh, d1_client=d1, r2_client=r2, prune=True, force=True)

    # Zero remote deletions occurred
    assert d1_store.get(tr.trace_id) is not None
    assert "media/cc/cccccccccccccccccccccccccccccccc.webp" in r2.objects
    assert r2.delete_calls == 0


def test_auto_mode_skips_when_below_thresholds_and_triggers_on_spillover_or_size(tmp_path: Path) -> None:
    snh = tmp_path / "SNH"
    out_dir = snh / "archives"
    snh.mkdir()
    cfg = Settings(kairo_env="local", kairo_archive_dir=out_dir)

    d1 = ArchivableFakeD1(file_size=5 * 1024 * 1024)
    r2 = ArchivableFakeR2()

    # First run triggers because no prior archive exists
    first = run_archive_pipeline(cfg, out_dir=out_dir, snh_root=snh, d1_client=d1, r2_client=r2, auto=True)
    assert first["skipped"] is False

    # Immediate second run skips because below thresholds and < 7 days old
    second = run_archive_pipeline(
        cfg, out_dir=out_dir, snh_root=snh, d1_client=d1, r2_client=r2, auto=True, d1_threshold_mb=325.0, r2_threshold_gb=6.5, cadence_days=7
    )
    assert second["skipped"] is True
    assert second["reason"] == "below_thresholds"

    # Crossing D1 threshold triggers immediately
    d1.file_size = 360 * 1024 * 1024
    usage = get_cloud_usage(cfg, out_dir=out_dir, snh_root=snh, d1_client=d1, r2_client=r2)
    assert usage["d1"]["file_size_mb"] == 360.0
    third = run_archive_pipeline(
        cfg, out_dir=out_dir, snh_root=snh, d1_client=d1, r2_client=r2, auto=True, d1_threshold_mb=325.0, r2_threshold_gb=6.5, cadence_days=7
    )
    assert third["skipped"] is False
    assert "d1_size_mb>=325.0" in third["manifest"]["trigger_reasons"]


def test_d1_spillover_preserves_rows_if_r2_fails_and_spills_when_over_limit() -> None:
    d1 = ArchivableFakeD1(file_size=450 * 1024 * 1024)
    bad_r2 = ArchivableFakeR2(fail_puts=True)
    store_fail = CloudflareD1TraceStore(d1, max_rows=2, spillover_client=bad_r2, spillover_threshold_mb=400.0)
    tr1 = _make_trace("2026-12-20T01:00:00+00:00", "Q1")
    tr2 = _make_trace("2026-12-20T02:00:00+00:00", "Q2")
    store_fail.save(tr1)
    store_fail.save(tr2)

    with pytest.raises(RuntimeError, match="simulated R2 outage"):
        store_fail.spillover_oldest_to_r2(trace_batch=1, event_batch=0)
    # Rows MUST remain untouched when R2 spillover fails
    assert store_fail.get(tr1.trace_id) is not None
    assert store_fail.get(tr2.trace_id) is not None

    # With healthy R2, oldest row is safely spilled & removed from D1
    good_r2 = ArchivableFakeR2()
    store_ok = CloudflareD1TraceStore(d1, max_rows=1, spillover_client=good_r2, spillover_threshold_mb=400.0)
    res = store_ok.spillover_oldest_to_r2(trace_batch=1, event_batch=0)
    assert res["spilled"] is True
    assert store_ok.get(tr1.trace_id) is None
    assert store_ok.get(tr2.trace_id) is not None
    assert len(good_r2.objects) == 1
    assert sqlite3.connect(":memory:") is not None
