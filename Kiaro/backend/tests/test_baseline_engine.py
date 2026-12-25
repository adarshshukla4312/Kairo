"""Vertical-slice tests for SQLite schema migration, baseline aggregation, diffing, APIs, and CLI."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from app.baselines.runners import BaselineRunner
from app.config import Settings
from app.contracts import (
    BaselineSnapshot,
    ComponentEvent,
    ControlPlaneSignals,
    EmbeddingGateScores,
    InferRequest,
    LatencyPercentiles,
)
from app.engine.orchestrator import KairoOrchestrator
from app.main import create_app
from app.media.store import MediaStore
from app.telemetry.baseline import build_baseline_snapshot, compare_baselines
from app.telemetry.store import TraceStore
from fastapi.testclient import TestClient
from scripts import establish_baseline
from tests.test_orchestrator import FakeGateBundle, FakePromptGuard, FakeProviderHub


def test_legacy_trace_db_migration_and_pruning(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    # Create an old 11-column traces table with one row
    hub = FakeProviderHub(groq_replies={"qwen/qwen3.8-27b": ("Tokyo.", "stop")})
    orch = KairoOrchestrator(
        hub=hub,
        guard=FakePromptGuard(),
        gates=FakeGateBundle(EmbeddingGateScores(p_simple=0.95, simple_passed=True, gates_loaded=True)),
    )
    old_trace = orch.run(InferRequest(query="Capital of Japan?"))

    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE traces (
            trace_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            query TEXT NOT NULL,
            plan TEXT NOT NULL,
            stop_reason TEXT NOT NULL,
            wall_ms REAL NOT NULL,
            under_sla INTEGER NOT NULL,
            blocked INTEGER NOT NULL,
            calibrated_conf REAL NOT NULL,
            total_equiv_usd REAL NOT NULL,
            payload_json TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO traces VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            old_trace.trace_id,
            old_trace.created_at,
            old_trace.query,
            old_trace.plan.value,
            old_trace.stop_reason,
            old_trace.wall_ms,
            1,
            0,
            old_trace.confidence.calibrated,
            old_trace.cost.total_equiv_usd,
            old_trace.model_dump_json(),
        ),
    )
    conn.commit()
    conn.close()

    # Open migrated store with max_rows=2 to verify migration + pruning
    store = TraceStore(db_path, max_rows=2)
    assert store.get(old_trace.trace_id) is not None
    t2 = orch.run(InferRequest(query="Capital of France?"))
    t3 = orch.run(InferRequest(query="Capital of Spain?"))
    store.save(t2)
    store.save(t3)

    counts = store.counts()
    assert counts["traces"] == 2
    assert store.get_spans(t3.trace_id)

    # Save & filter component events
    store.save_event(
        ComponentEvent(
            event_id="ev_1",
            created_at="2026-12-25T10:00:00Z",
            request_id="req_x",
            environment="local",
            run_tag="smoke",
            component="stt",
            operation="transcribe_api",
            status="ok",
            duration_ms=145.5,
            attributes={"engine": "groq_whisper_turbo"},
        )
    )
    evs = store.list_events(component="stt", run_tag="smoke")
    assert len(evs) == 1
    assert evs[0].attributes["engine"] == "groq_whisper_turbo"


def test_baseline_snapshot_diff_and_telemetry_api(tmp_path: Path) -> None:
    cfg = Settings(
        kairo_env="local",
        kairo_run_tag="tag_a",
        kairo_log_to_file=False,
        trace_db_path=tmp_path / "traces.db",
        rag_db_path=tmp_path / "rag.db",
    )
    store = TraceStore(cfg.trace_db_path)
    hub = FakeProviderHub(
        signals=ControlPlaneSignals(high_risk=0.2, complexity_score=0.4, needs_calc=0.7),
        groq_replies={"qwen/qwen3.8-27b": ("42.", "stop"), "openai/gpt-oss-120b": ("42.", "stop")},
    )
    guard = FakePromptGuard()
    gates = FakeGateBundle(EmbeddingGateScores(p_simple=0.2, p_web=0.05, simple_passed=False, gates_loaded=True))
    orch = KairoOrchestrator(hub=hub, guard=guard, gates=gates, media_store=MediaStore(), settings=cfg)
    app = create_app(
        settings=cfg,
        orchestrator=orch,
        baselines=BaselineRunner(hub=hub, guard=guard),
        trace_store=store,
        hub=hub,
        gates=gates,
    )
    client = TestClient(app)

    r_inf = client.post("/api/v1/infer", json={"query": "Compute 6 * 7"})
    assert r_inf.status_code == 200
    tid = r_inf.json()["trace_id"]

    # Spans endpoint
    r_sp = client.get(f"/api/v1/traces/{tid}/spans")
    assert r_sp.status_code == 200
    assert len(r_sp.json()["spans"]) >= 4

    # Health exposes telemetry counts
    r_h = client.get("/api/v1/health")
    assert r_h.status_code == 200
    assert r_h.json()["telemetry"]["traces"] >= 1
    assert r_h.json()["environment"] == "local"

    # Filtered traces endpoint
    r_tr = client.get("/api/v1/traces", params={"run_tag": "tag_a"})
    assert r_tr.status_code == 200
    assert any(row["trace_id"] == tid for row in r_tr.json()["traces"])

    # Live baseline & saved baseline CRUD + compare route ordering
    r_live = client.get("/api/v1/telemetry/baseline", params={"run_tag": "tag_a"})
    assert r_live.status_code == 200
    assert r_live.json()["n_traces"] == 1
    assert "orchestrator.stage1_control_plane" in r_live.json()["stage_latencies"]

    r_b1 = client.post("/api/v1/telemetry/baselines", json={"name": "base_a", "run_tag": "tag_a"})
    r_b2 = client.post("/api/v1/telemetry/baselines", json={"name": "cand_a", "run_tag": "tag_a"})
    assert r_b1.status_code == 200 and r_b2.status_code == 200
    b1_id, b2_id = r_b1.json()["baseline_id"], r_b2.json()["baseline_id"]

    r_list = client.get("/api/v1/telemetry/baselines")
    assert r_list.status_code == 200
    assert len(r_list.json()["baselines"]) == 2

    r_cmp = client.get("/api/v1/telemetry/baselines/compare", params={"base_id": b1_id, "candidate_id": b2_id})
    assert r_cmp.status_code == 200
    assert r_cmp.json()["passed"] is True

    r_one = client.get(f"/api/v1/telemetry/baselines/{b1_id}")
    assert r_one.status_code == 200
    assert r_one.json()["name"] == "base_a"

    # Export JSONL and JSON
    r_jsonl = client.get("/api/v1/telemetry/export", params={"format": "jsonl", "run_tag": "tag_a"})
    assert r_jsonl.status_code == 200
    assert json.loads(r_jsonl.text.strip())["trace_id"] == tid

    r_json = client.get("/api/v1/telemetry/export", params={"format": "json", "run_tag": "tag_a"})
    assert r_json.status_code == 200
    assert len(r_json.json()) == 1

    # Compare regressions explicitly
    base_snap = BaselineSnapshot(
        baseline_id="b1",
        name="base",
        created_at="2026-12-25T00:00:00Z",
        environment="local",
        n_traces=10,
        under_sla_pct=95.0,
        wall_ms=LatencyPercentiles(n=10, mean_ms=500.0, p50_ms=480.0, p95_ms=800.0, p99_ms=900.0, max_ms=950.0),
        quality_metrics={"accuracy_pct": 97.0},
    )
    cand_snap = BaselineSnapshot(
        baseline_id="b2",
        name="cand",
        created_at="2026-12-25T01:00:00Z",
        environment="local",
        n_traces=10,
        under_sla_pct=80.0,
        wall_ms=LatencyPercentiles(n=10, mean_ms=900.0, p50_ms=850.0, p95_ms=1500.0, p99_ms=1800.0, max_ms=1900.0),
        quality_metrics={"accuracy_pct": 90.0},
    )
    diff = compare_baselines(base_snap, cand_snap)
    assert diff.passed is False
    assert any("p95_latency_regression" in r for r in diff.regressions)
    assert any("sla_drop" in r for r in diff.regressions)
    assert any("accuracy_drop" in r for r in diff.regressions)

    # CLI smoke tests: snapshot, inspect, diff
    snap_dir = tmp_path / "snaps"
    rc_snap = establish_baseline.main(["snapshot", "--name", "cli_base", "--db", str(cfg.trace_db_path), "--out-dir", str(snap_dir)])
    assert rc_snap == 0
    assert (snap_dir / "cli_base.json").is_file()
    assert (snap_dir / "cli_base.md").is_file()

    rc_insp = establish_baseline.main(["inspect", tid, "--db", str(cfg.trace_db_path)])
    assert rc_insp == 0

    b_file = tmp_path / "base.json"
    c_file = tmp_path / "cand.json"
    b_file.write_text(base_snap.model_dump_json(), encoding="utf-8")
    c_file.write_text(cand_snap.model_dump_json(), encoding="utf-8")
    rc_diff = establish_baseline.main(["diff", str(b_file), str(c_file), "--db", str(cfg.trace_db_path), "--fail-on-regression"])
    assert rc_diff == 2

    # Ensure build_baseline_snapshot handles empty DB cleanly
    empty_store = TraceStore(tmp_path / "empty.db")
    empty_snap = build_baseline_snapshot(empty_store, name="empty")
    assert empty_snap.n_traces == 0
