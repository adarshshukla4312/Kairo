"""Vertical-slice tests for Cloudflare D1 client, CloudflareD1TraceStore, HybridTraceStore, and API."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from app.baselines.runners import BaselineRunner
from app.config import Settings
from app.contracts import (
    BaselineSnapshot,
    ComponentEvent,
    EmbeddingGateScores,
    InferRequest,
    LatencyPercentiles,
    TraceSpan,
)
from app.engine.orchestrator import KairoOrchestrator
from app.main import create_app
from app.telemetry.d1_store import (
    CloudflareD1Client,
    CloudflareD1TraceStore,
    HybridTraceStore,
    create_trace_store,
)
from app.telemetry.store import TraceStore
from fastapi.testclient import TestClient
from tests.test_orchestrator import FakeGateBundle, FakePromptGuard, FakeProviderHub


class FakeD1Client:
    """In-memory SQLite fake enforcing Cloudflare D1's 100-bound-parameter hard limit."""

    def __init__(self, *, fail_reads: bool = False, fail_writes: bool = False) -> None:
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self.fail_reads = fail_reads
        self.fail_writes = fail_writes
        self.queries: list[tuple[str, list[Any]]] = []

    def query(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        safe_params = list(params or [])
        assert len(safe_params) <= 100, f"Exceeded D1 100-param limit: {len(safe_params)}"
        self.queries.append((sql, safe_params))
        is_read = sql.lstrip().upper().startswith(("SELECT", "PRAGMA"))
        if is_read and self.fail_reads:
            raise RuntimeError("simulated D1 read outage")
        if (not is_read) and self.fail_writes:
            raise RuntimeError("simulated D1 write outage")
        cur = self._conn.execute(sql, safe_params)
        self._conn.commit()
        if cur.description is None:
            return []
        return [dict(row) for row in cur.fetchall()]


def _make_sample_trace(query: str = "Where is Taj Mahal?", *, env: str = "local", run_tag: str = "t1", n_spans: int = 19):
    hub = FakeProviderHub(groq_replies={"qwen/qwen3.8-27b": ("Agra, India.", "stop")})
    orch = KairoOrchestrator(
        hub=hub,
        guard=FakePromptGuard(),
        gates=FakeGateBundle(EmbeddingGateScores(p_simple=0.95, simple_passed=True, gates_loaded=True)),
        settings=Settings(kairo_env=env, kairo_run_tag=run_tag),
    )
    tr = orch.run(InferRequest(query=query))
    tr.environment = env
    tr.run_tag = run_tag
    tr.spans = [
        TraceSpan(
            span_id=f"{tr.trace_id}_sp_{i:02d}",
            parent_span_id=None if i == 0 else f"{tr.trace_id}_sp_00",
            trace_id=tr.trace_id,
            request_id=tr.request_id,
            component="stage",
            operation=f"op_{i}",
            started_at="2026-12-25T18:00:00Z",
            start_offset_ms=float(i),
            duration_ms=float(i + 1),
            status="ok",
            attributes={"idx": i},
        )
        for i in range(n_spans)
    ]
    return tr


def test_d1_trace_store_schema_chunked_spans_and_filters() -> None:
    d1 = FakeD1Client()
    store = CloudflareD1TraceStore(d1, max_rows=50)

    tr_local = _make_sample_trace("Local query", env="local", run_tag="dev", n_spans=19)
    tr_prod = _make_sample_trace("Prod query", env="production", run_tag="prod-v4", n_spans=4)
    store.save(tr_local)
    store.save(tr_prod)

    # 19 spans must round-trip intact via 8+8+3 chunked inserts (never exceeding 100 params)
    local_spans = store.get_spans(tr_local.trace_id)
    assert len(local_spans) == 19
    assert local_spans[0].attributes["idx"] == 0
    assert local_spans[-1].attributes["idx"] == 18

    # Filter by environment & run_tag
    assert len(store.list_recent(environment="production")) == 1
    assert store.list_recent(environment="production")[0]["trace_id"] == tr_prod.trace_id
    assert len(store.list_recent(run_tag="dev")) == 1

    # Events + Baselines + counts
    ev = ComponentEvent(
        event_id="ev_d1_1",
        created_at="2026-12-25T18:05:00Z",
        request_id=tr_prod.request_id,
        trace_id=tr_prod.trace_id,
        environment="production",
        run_tag="prod-v4",
        component="stt",
        operation="transcribe_api",
        status="ok",
        duration_ms=112.5,
        attributes={"engine": "groq_whisper_turbo"},
    )
    store.save_event(ev)
    assert len(store.list_events(environment="production", component="stt")) == 1

    snap = BaselineSnapshot(
        baseline_id="bl_d1_1",
        name="prod_base",
        created_at="2026-12-25T18:10:00Z",
        environment="production",
        run_tag="prod-v4",
        n_traces=1,
        under_sla_pct=100.0,
        wall_ms=LatencyPercentiles(n=1, mean_ms=420.0, p50_ms=420.0, p95_ms=420.0, p99_ms=420.0, max_ms=420.0),
    )
    store.save_baseline(snap)
    assert store.get_baseline("bl_d1_1") is not None
    assert len(store.list_baselines()) == 1

    assert store.counts() == {"traces": 2, "spans": 23, "events": 1, "baselines": 1}


def test_d1_client_http_contract_retry_and_secret_safety() -> None:
    class _FakeResp:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self) -> dict[str, Any]:
            return self._payload

    calls: list[dict[str, Any]] = []

    class _FakeSession:
        def __init__(self, responses: list[_FakeResp]) -> None:
            self._responses = list(responses)

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float):
            calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
            return self._responses.pop(0)

    secret = "cf_d1_super_secret_token_xyz"
    client = CloudflareD1Client("acct_123", secret, database_id="db_456")
    client._tls.session = _FakeSession(
        [
            _FakeResp(503, {"success": False, "errors": [{"code": 7400, "message": "temporary"}]}),
            _FakeResp(200, {"success": True, "result": [{"success": True, "results": [{"cnt": 7}]}]}),
        ]
    )
    rows = client.query("SELECT COUNT(*) AS cnt FROM traces WHERE environment = ?", ["production"])
    assert rows == [{"cnt": 7}]
    assert len(calls) == 2
    assert calls[0]["url"].endswith("/accounts/acct_123/d1/database/db_456/query")
    assert calls[0]["headers"]["Authorization"] == f"Bearer {secret}"
    assert calls[0]["json"]["params"] == ["production"]

    # Auth error must never leak API token
    client._tls.session = _FakeSession(
        [_FakeResp(401, {"success": False, "errors": [{"code": 10000, "message": "Authentication error"}]})]
    )
    with pytest.raises(RuntimeError) as exc_info:
        client.query("SELECT 1")
    assert secret not in str(exc_info.value)


def test_hybrid_store_async_replication_unified_reads_fallback_and_sync(tmp_path: Path) -> None:
    d1_client = FakeD1Client()
    remote = CloudflareD1TraceStore(d1_client)
    local = TraceStore(tmp_path / "local.db")
    hybrid = HybridTraceStore(local, remote, database_id="12345678-abcd-efgh", sync_write=False)
    try:
        # Write a production trace straight to D1
        tr_prod = _make_sample_trace("Prod run", env="production", run_tag="prod", n_spans=2)
        remote.save(tr_prod)

        # Write a local trace through HybridTraceStore (async background replication)
        tr_local = _make_sample_trace("Local run", env="local", run_tag="local-dev", n_spans=3)
        hybrid.save(tr_local)
        assert hybrid.flush(timeout_s=5.0) is True

        # Unified read sees BOTH local and production traces!
        both = hybrid.list_recent(limit=10)
        ids = {r["trace_id"] for r in both}
        assert {tr_prod.trace_id, tr_local.trace_id} <= ids
        assert len(hybrid.get_spans(tr_local.trace_id)) == 3

        # Simulate D1 outage -> graceful local fallback on reads & writes
        d1_client.fail_reads = True
        d1_client.fail_writes = True
        tr_offline = _make_sample_trace("Offline run", env="local", run_tag="offline", n_spans=2)
        hybrid.save(tr_offline)
        assert hybrid.flush(timeout_s=5.0) is True

        fallback_rows = hybrid.list_recent(limit=10)
        assert any(r["trace_id"] == tr_offline.trace_id for r in fallback_rows)
        info = hybrid.backend_info()
        assert info["mode"] == "d1_hybrid"
        assert info["d1_healthy"] is False
        assert info["write_errors"] >= 1
        assert info["read_fallbacks"] >= 1

        # Restore D1 and run sync_local_to_remote -> offline trace backfilled!
        d1_client.fail_reads = False
        d1_client.fail_writes = False
        sync_res = hybrid.sync_local_to_remote()
        assert sync_res["synced"] is True
        assert sync_res["errors"] == 0
        assert remote.get(tr_offline.trace_id) is not None
    finally:
        hybrid.close(timeout_s=2.0)


def test_factory_and_api_telemetry_backend_and_sync(tmp_path: Path) -> None:
    # Auto without D1 creds -> local SQLite
    cfg_local = Settings(
        kairo_telemetry_backend="auto",
        cloudflare_account_id="",
        cloudflare_api_token="",
        cloudflare_d1_database_id="",
        cloudflare_d1_api_token="",
        trace_db_path=tmp_path / "l1.db",
        rag_db_path=tmp_path / "r1.db",
        kairo_log_to_file=False,
    )
    s_local = create_trace_store(cfg_local)
    assert isinstance(s_local, TraceStore)

    # Auto with D1 creds -> HybridTraceStore
    cfg_d1 = Settings(
        kairo_telemetry_backend="auto",
        cloudflare_account_id="acct_x",
        cloudflare_d1_api_token="tok_x",
        cloudflare_d1_database_id="db_x",
        trace_db_path=tmp_path / "l2.db",
        kairo_d1_sync_write=True,
    )
    s_d1 = create_trace_store(cfg_d1)
    assert isinstance(s_d1, HybridTraceStore)
    s_d1.close()

    # Explicit sqlite overrides D1 creds
    cfg_force_sq = cfg_d1.model_copy(update={"kairo_telemetry_backend": "sqlite"})
    s_force = create_trace_store(cfg_force_sq)
    assert isinstance(s_force, TraceStore)

    # API /health and /telemetry/sync with HybridTraceStore
    d1_client = FakeD1Client()
    hybrid = HybridTraceStore(
        local=TraceStore(tmp_path / "api_local.db"),
        remote=CloudflareD1TraceStore(d1_client),
        database_id="db_api_123456",
        sync_write=True,
    )
    hub = FakeProviderHub(groq_replies={"qwen/qwen3.8-27b": ("Agra.", "stop")})
    guard = FakePromptGuard()
    gates = FakeGateBundle(EmbeddingGateScores(p_simple=0.95, simple_passed=True, gates_loaded=True))
    app = create_app(
        settings=cfg_local,
        orchestrator=KairoOrchestrator(hub=hub, guard=guard, gates=gates, settings=cfg_local),
        baselines=BaselineRunner(hub=hub, guard=guard),
        trace_store=hybrid,
        hub=hub,
        gates=gates,
    )
    client = TestClient(app)
    r_h = client.get("/api/v1/health")
    assert r_h.status_code == 200
    assert r_h.json()["telemetry_backend"]["mode"] == "d1_hybrid"

    assert client.post("/api/v1/infer", json={"query": "Where is Taj Mahal?"}).status_code == 200
    r_sync = client.post("/api/v1/telemetry/sync")
    assert r_sync.status_code == 200
    assert r_sync.json()["synced"] is True
    assert r_sync.json()["traces"] == 1
    hybrid.close()
