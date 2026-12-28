"""Unit and integration tests for KAIRO tracing and opt-in LangSmith REST batch exporter."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from app.config import Settings
from app.contracts import (
    CallTelemetry,
    EmbeddingGateScores,
    InferRequest,
    TraceSpan,
)
from app.engine.orchestrator import KairoOrchestrator
from app.main import create_app
from app.providers.hub import ProviderHub
from app.telemetry.d1_store import create_trace_store
from app.telemetry.langsmith import (
    _VALID_RUN_TYPES,
    LangSmithBridge,
    LangSmithClient,
    LangSmithMirrorStore,
    span_tree_to_langsmith_runs,
    trace_to_langsmith_runs,
)
from app.telemetry.store import TraceStore
from app.telemetry.tracing import RunSpanRecorder, bind_request_context
from fastapi.testclient import TestClient
from tests.test_orchestrator import FakeGateBundle, FakePromptGuard, FakeProviderHub

_DOTTED_PART_RE = re.compile(r"^\d{8}T\d{6}\d{6}Z[0-9a-f\-]{36}$")
_ISO_US_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")


def _sample_trace(query: str = "Where is Taj Mahal?", *, with_secret: bool = False, linked_span_ids: bool = True):
    q = f"{query} lsv2_pt_1234567890abcdef gsk_secret1234567890" if with_secret else query
    hub = FakeProviderHub(groq_replies={"qwen/qwen3.8-27b": ("Agra, India.", "stop")})
    orch = KairoOrchestrator(
        hub=hub,
        guard=FakePromptGuard(),
        gates=FakeGateBundle(EmbeddingGateScores(p_simple=0.95, simple_passed=True, gates_loaded=True)),
        settings=Settings(kairo_env="local", kairo_run_tag="ls-test"),
    )
    tr = orch.run(InferRequest(query=q))
    tr.created_at = "2026-12-26T20:00:00.000123Z"
    tr.session_id = "sess_abc"
    tr.spans = [
        TraceSpan(
            span_id="sp_s1",
            parent_span_id=None,
            trace_id=tr.trace_id,
            request_id=tr.request_id,
            component="orchestrator",
            operation="stage1_control_plane",
            started_at="2026-12-26T20:00:00.010250Z",
            ended_at="2026-12-26T20:00:00.200750Z",
            start_offset_ms=10.127,
            duration_ms=190.5,
            status="ok",
            inputs={"query": q, "policy_mode": "auto"},
            outputs={"skipped_clef": False, "router_model": "@cf/cloudflare/clef-omni"},
            attributes={"api_key": "should-be-redacted"},
        ),
        TraceSpan(
            span_id="sp_clef",
            parent_span_id="sp_s1",
            trace_id=tr.trace_id,
            request_id=tr.request_id,
            component="provider.clef",
            operation="decision_route",
            started_at="2026-12-26T20:00:00.012000Z",
            ended_at="2026-12-26T20:00:00.150000Z",
            start_offset_ms=11.877,
            duration_ms=138.0,
            status="ok",
            inputs={"state": {"user_query": q}, "api_key": "must-redact"},
            outputs={"high_risk": 0.05, "complexity_choice": "low", "complexity_probs": {"low": 0.9, "medium": 0.08, "high": 0.02}},
        ),
        TraceSpan(
            span_id="sp_rag",
            parent_span_id="sp_s1",
            trace_id=tr.trace_id,
            request_id=tr.request_id,
            component="rag",
            operation="retrieve",
            started_at="2026-12-26T20:00:00.152000Z",
            ended_at="2026-12-26T20:00:00.165000Z",
            start_offset_ms=151.877,
            duration_ms=13.0,
            status="ok",
            inputs={"query": q, "top_k": 3},
            outputs={
                "hits": 1,
                "documents": [{"page_content": "Taj Mahal is in Agra.", "metadata": {"doc_id": "kb_1", "title": "Landmarks"}}],
            },
        ),
        TraceSpan(
            span_id="sp_tavily",
            parent_span_id="sp_s1",
            trace_id=tr.trace_id,
            request_id=tr.request_id,
            component="provider.tavily",
            operation="web_search",
            started_at="2026-12-26T20:00:00.013000Z",
            ended_at="2026-12-26T20:00:00.195000Z",
            start_offset_ms=12.877,
            duration_ms=182.0,
            status="ok",
            inputs={"query": q, "depth": "fast"},
            outputs={"result_count": 1, "results": [{"title": "Wiki", "url": "https://example.com", "content": "Agra"}]},
        ),
        TraceSpan(
            span_id="sp_s3",
            parent_span_id=None,
            trace_id=tr.trace_id,
            request_id=tr.request_id,
            component="orchestrator",
            operation="stage3_execute_plan",
            started_at="2026-12-26T20:00:00.205000Z",
            ended_at="2026-12-26T20:00:00.420000Z",
            start_offset_ms=204.877,
            duration_ms=215.0,
            status="ok",
            inputs={"plan": "P2_FAST_SINGLE", "band": "B2_FAST"},
            outputs={"stop_reason": "fast_path_sufficient"},
        ),
        TraceSpan(
            span_id="sp_llm_prim",
            parent_span_id="sp_s3",
            trace_id=tr.trace_id,
            request_id=tr.request_id,
            component="provider.groq",
            operation="chat.primary",
            started_at="2026-12-26T20:00:00.206000Z",
            ended_at="2026-12-26T20:00:00.416000Z",
            start_offset_ms=205.877,
            duration_ms=210.0,
            status="ok",
            inputs={
                "provider": "groq",
                "model": "qwen/qwen3.8-27b",
                "role": "primary",
                "temperature": 0.0,
                "max_completion_tokens": 220,
                "reasoning_effort": "none",
                "messages": [{"role": "system", "content": "You are KAIRO."}, {"role": "user", "content": q}],
            },
            outputs={
                "content": "Agra, India.",
                "finish_reason": "stop",
                "ok": True,
                "prompt_tokens": 120,
                "completion_tokens": 40,
                "reasoning_tokens": 8,
                "queue_ms": 20.5,
                "completion_ms": 50.2,
                "tokens_per_sec": 796.8,
                "retries_429": 1,
                "equiv_usd": 0.000024,
            },
            events=[{"name": "rate_limited_429", "time": "2026-12-26T20:00:00.250000Z", "kwargs": {"attempt": 1}}],
        ),
        TraceSpan(
            span_id="sp_llm_ver",
            parent_span_id="sp_s3",
            trace_id=tr.trace_id,
            request_id=tr.request_id,
            component="provider.openrouter",
            operation="chat.verifier",
            started_at="2026-12-26T20:00:00.207000Z",
            ended_at="2026-12-26T20:00:00.419000Z",
            start_offset_ms=206.877,
            duration_ms=212.0,
            status="error",
            error="Bearer supersecret_token_xyz failed",
            inputs={
                "provider": "openrouter",
                "model": "deepseek/deepseek-v4.1-flash-1017",
                "role": "verifier",
                "messages": [{"role": "user", "content": q}],
            },
            outputs={"ok": False, "error": "Bearer supersecret_token_xyz failed"},
        ),
    ]
    tr.calls = [
        CallTelemetry(
            provider="cloudflare",
            model="@cf/cloudflare/clef-omni",
            role="router",
            wall_ms=138.0,
            equiv_usd=0.00005,
            ok=True,
            span_id="sp_clef" if linked_span_ids else "",
        ),
        CallTelemetry(
            provider="tavily",
            model="tavily-fast",
            role="web_search",
            wall_ms=182.0,
            equiv_usd=0.004,
            ok=True,
            span_id="sp_tavily" if linked_span_ids else "",
        ),
        CallTelemetry(
            provider="groq",
            model="qwen/qwen3.8-27b",
            role="primary",
            wall_ms=210.0,
            total_attempt_wall_ms=210.0,
            prompt_tokens=120,
            completion_tokens=40,
            reasoning_tokens=8,
            equiv_usd=0.000024,
            ok=True,
            span_id="sp_llm_prim" if linked_span_ids else "",
            temperature=0.0,
            max_tokens=220,
            reasoning_effort="none",
        ),
        CallTelemetry(
            provider="openrouter",
            model="deepseek/deepseek-v4.1-flash-1017",
            role="verifier",
            wall_ms=212.0,
            prompt_tokens=200,
            completion_tokens=80,
            equiv_usd=0.000012,
            ok=False,
            error="Bearer supersecret_token_xyz failed",
            span_id="sp_llm_ver" if linked_span_ids else "",
        ),
    ]
    return tr


class FakeLangSmithTransport:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.batches: list[list[dict[str, Any]]] = []

    def post_batch(self, runs: list[dict[str, Any]]) -> dict[str, Any]:
        if self.fail:
            raise RuntimeError("simulated LangSmith outage lsv2_pt_should_scrub")
        self.batches.append(runs)
        return {"posted": len(runs), "chunks": 1}


def test_disabled_by_default_and_placeholder_key_ignored(tmp_path: Path) -> None:
    cfg_default = Settings(
        trace_db_path=tmp_path / "t1.db",
        kairo_telemetry_backend="sqlite",
        langsmith_tracing=False,
        langsmith_api_key="",
        langsmith_agent_id="",
    )
    assert cfg_default.langsmith_enabled is False
    bridge = LangSmithBridge(cfg_default)
    assert bridge.enabled is False
    assert bridge.backend_info()["enabled"] is False
    assert bridge.enqueue_trace(_sample_trace()) is False
    store = create_trace_store(cfg_default, langsmith_bridge=bridge)
    assert isinstance(store, TraceStore)
    assert not isinstance(store, LangSmithMirrorStore)

    cfg_placeholder = Settings(
        trace_db_path=tmp_path / "t2.db",
        langsmith_tracing=True,
        langsmith_api_key="your_langsmith_api_key_here",
    )
    assert cfg_placeholder.langsmith_enabled is False


@pytest.mark.parametrize("linked_span_ids", [True, False])
def test_trace_to_langsmith_merges_calls_no_duplicates_and_full_properties(linked_span_ids: bool) -> None:
    tr = _sample_trace(with_secret=True, linked_span_ids=linked_span_ids)
    runs_a = trace_to_langsmith_runs(tr, project_name="kairo-test", scrub_content=False)
    runs_b = trace_to_langsmith_runs(tr, project_name="kairo-test", scrub_content=False)

    # Deterministic IDs + ZERO duplicate runs (1 root + 7 spans; calls merged 1:1!)
    assert [r["id"] for r in runs_a] == [r["id"] for r in runs_b]
    assert len(runs_a) == 1 + len(tr.spans)

    by_name = {r["name"]: r for r in runs_a}
    root = by_name["kairo.infer"]
    s1 = by_name["orchestrator.stage1_control_plane"]
    s3 = by_name["orchestrator.stage3_execute_plan"]
    clef = by_name["provider.clef.decision_route"]
    rag = by_name["rag.retrieve"]
    tavily = by_name["provider.tavily.web_search"]
    llm_prim = by_name["qwen/qwen3.8-27b (primary)"]
    llm_ver = by_name["deepseek/deepseek-v4.1-flash-1017 (verifier)"]

    assert root["run_type"] == "chain"
    assert root["id"] == root["trace_id"]
    assert root["extra"]["metadata"]["thread_id"] == "sess_abc"
    assert root["extra"]["runtime"]["sdk"] == "kairo-langsmith-rest"
    assert root["start_time"] == "2026-12-26T20:00:00.000123Z"
    assert "lsv2_pt_" not in root["inputs"]["query"]
    assert "gsk_secret" not in root["inputs"]["query"]
    assert "[REDACTED_SECRET]" in root["inputs"]["query"]

    # True hierarchy: NO floating calls under root!
    assert clef["parent_run_id"] == s1["id"]
    assert clef["run_type"] == "chain"
    assert clef["inputs"]["api_key"] == "[REDACTED]"
    assert clef["outputs"]["complexity_probs"]["low"] == 0.9
    assert clef["extra"]["metadata"]["usage_metadata"]["total_cost"] == pytest.approx(0.00005)

    assert rag["parent_run_id"] == s1["id"]
    assert rag["run_type"] == "retriever"
    assert rag["outputs"]["documents"][0]["metadata"]["doc_id"] == "kb_1"

    assert tavily["parent_run_id"] == s1["id"]
    assert tavily["run_type"] == "tool"
    assert tavily["extra"]["metadata"]["usage_metadata"]["total_cost"] == pytest.approx(0.004)

    assert llm_prim["parent_run_id"] == s3["id"]
    assert llm_prim["run_type"] == "llm"
    assert llm_prim["start_time"] == "2026-12-26T20:00:00.206000Z"
    assert llm_prim["end_time"] == "2026-12-26T20:00:00.416000Z"
    assert llm_prim["inputs"]["messages"][0][0]["id"][-1] == "SystemMessage"
    assert llm_prim["inputs"]["messages"][0][1]["id"][-1] == "HumanMessage"
    assert llm_prim["outputs"]["generations"][0][0]["text"] == "Agra, India."
    assert llm_prim["extra"]["invocation_params"]["max_completion_tokens"] == 220
    assert llm_prim["extra"]["invocation_params"]["reasoning_effort"] == "none"
    um = llm_prim["extra"]["metadata"]["usage_metadata"]
    assert um["input_tokens"] == 120
    assert um["output_tokens"] == 40
    assert um["total_tokens"] == 160
    assert um["output_token_details"] == {"reasoning": 8}
    assert um["input_cost"] == pytest.approx(0.000012)
    assert um["output_cost"] == pytest.approx(0.000012)
    assert um["total_cost"] == pytest.approx(0.000024)
    ev_names = [e["name"] for e in llm_prim["events"]]
    assert ev_names == ["start", "rate_limited_429", "end"]

    assert llm_ver["parent_run_id"] == s3["id"]
    assert llm_ver["status"] == "error"
    assert "supersecret_token_xyz" not in llm_ver["error"]
    assert any(e["name"] == "error" for e in llm_ver["events"])

    # Every run has microsecond ISO timestamps, valid dotted_order, and events array
    for r in runs_a:
        assert r["run_type"] in _VALID_RUN_TYPES
        assert r["trace_id"] == root["id"]
        assert _ISO_US_RE.match(r["start_time"])
        assert _ISO_US_RE.match(r["end_time"])
        assert r["start_time"] <= r["end_time"]
        assert r["events"][0]["name"] == "start"
        assert r["events"][-1]["name"] == "end"
        parts = r["dotted_order"].split(".")
        assert all(_DOTTED_PART_RE.match(p) for p in parts)
        assert parts == sorted(parts)


def test_trace_to_langsmith_runs_handles_cycles_and_content_scrubbing() -> None:
    tr = _sample_trace("Private patient email alice@example.com")
    tr.spans = [
        TraceSpan(
            span_id="sp_a",
            parent_span_id="sp_b",
            trace_id=tr.trace_id,
            component="guard",
            operation="check_a",
            started_at="2026-12-26T20:00:00.010123Z",
            start_offset_ms=10.0,
            duration_ms=5.0,
            status="ok",
        ),
        TraceSpan(
            span_id="sp_b",
            parent_span_id="sp_a",
            trace_id=tr.trace_id,
            component="guard",
            operation="check_b",
            started_at="2026-12-26T20:00:00.015456Z",
            start_offset_ms=15.0,
            duration_ms=5.0,
            status="ok",
        ),
    ]
    # Unlinked calls fall back cleanly as standalone legacy_unlinked runs
    for c in tr.calls:
        c.span_id = ""
    runs = trace_to_langsmith_runs(tr, project_name="kairo-private", scrub_content=True)
    root = runs[0]
    assert root["inputs"]["query"].startswith("[redacted len=")
    assert "alice@example.com" not in root["inputs"]["query"]
    assert root["outputs"]["answer"].startswith("[redacted len=")
    assert len(runs) == 1 + len(tr.spans) + len(tr.calls)


def test_langsmith_client_headers_chunking_retry_and_secret_safe_errors() -> None:
    client = LangSmithClient(
        api_key="lsv2_pt_testkey_1234567890",
        endpoint="https://api.smith.langchain.com/",
        workspace_id="ws-123",
        timeout_s=5.0,
    )
    sess = MagicMock()
    r_503 = MagicMock(status_code=503, text="temp unavailable")
    r_ok = MagicMock(status_code=202, text="{}")
    sess.post.side_effect = [r_503, r_ok, r_ok]
    client._tls.session = sess

    runs = [{"id": f"r{i}"} for i in range(60)]
    res = client.post_batch(runs)
    assert res == {"posted": 60, "chunks": 2}
    assert sess.post.call_count == 3
    first_call = sess.post.call_args_list[0]
    assert first_call.args[0] == "https://api.smith.langchain.com/api/v1/runs/batch"
    assert first_call.kwargs["headers"]["x-api-key"] == "lsv2_pt_testkey_1234567890"
    assert first_call.kwargs["headers"]["x-tenant-id"] == "ws-123"
    assert len(first_call.kwargs["json"]["post"]) == 50
    assert len(sess.post.call_args_list[2].kwargs["json"]["post"]) == 10

    sess.post.side_effect = [MagicMock(status_code=401, text="invalid key lsv2_pt_testkey_1234567890")]
    with pytest.raises(RuntimeError) as exc_info:
        client.post_batch([{"id": "x"}])
    assert "lsv2_pt_testkey" not in str(exc_info.value)


def test_bridge_async_mirroring_and_failure_isolation() -> None:
    cfg = Settings(
        langsmith_tracing=True,
        langsmith_api_key="lsv2_pt_dummy_1234567890",
        langsmith_agent_id="",
        langsmith_project="kairo-p",
    )
    transport = FakeLangSmithTransport()
    bridge = LangSmithBridge(cfg, client=transport, sync_write=False)
    tr = _sample_trace()
    assert bridge.enqueue_trace(tr) is True
    assert bridge.flush(timeout_s=5.0) is True
    assert len(transport.batches) == 1
    info = bridge.backend_info()
    assert info["enabled"] is True
    assert info["healthy"] is True
    assert info["exported_traces"] == 1
    assert info["errors"] == 0

    transport.fail = True
    assert bridge.enqueue_trace(tr) is True
    assert bridge.flush(timeout_s=5.0) is True
    err_info = bridge.backend_info()
    assert err_info["healthy"] is False
    assert err_info["errors"] == 1
    assert "lsv2_pt_" not in err_info["last_error"]
    bridge.close()


def test_call_groq_chat_tracks_total_wall_ms_across_429_retries_and_links_span_id() -> None:
    hub = ProviderHub(Settings(groq_api_key="gsk_test_1234567890"))
    r_429 = MagicMock(status_code=429, headers={"retry-after": "0.05"}, text="rate limit")
    r_ok = MagicMock(
        status_code=200,
        json=lambda: {
            "choices": [{"message": {"content": "Rome."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5, "queue_time": 0.01, "completion_time": 0.02},
        },
    )
    fake_sess = MagicMock()
    fake_sess.post.side_effect = [r_429, r_ok]
    recorder = RunSpanRecorder(trace_id="tr_retry", request_id="req_retry", session_id="s1")
    with patch.object(hub, "_session", return_value=fake_sess), patch("app.providers.hub.time.sleep") as mock_sleep:
        with bind_request_context(trace_id="tr_retry", recorder=recorder):
            ans, tel = hub.call_groq_chat("qwen/qwen3.8-27b", [{"role": "user", "content": "Capital of Italy?"}])
    assert ans == "Rome."
    assert tel.retries_429 == 1
    assert tel.span_id
    assert any(sp.span_id == tel.span_id for sp in recorder.spans())
    sp = next(sp for sp in recorder.spans() if sp.span_id == tel.span_id)
    assert any(ev["name"] == "rate_limited_429" for ev in sp.events)
    assert sp.inputs["messages"][0]["content"] == "Capital of Italy?"
    assert sp.outputs["content"] == "Rome."
    mock_sleep.assert_called_once()


def test_app_health_infer_and_distinct_stage4_gates_mirror_to_langsmith(tmp_path: Path) -> None:
    cfg = Settings(
        trace_db_path=tmp_path / "traces.db",
        rag_db_path=tmp_path / "rag.db",
        kairo_telemetry_backend="sqlite",
        kairo_media_backend="local",
        kairo_media_disk_cache_dir=tmp_path / "media",
        kairo_log_to_file=False,
        langsmith_tracing=True,
        langsmith_api_key="lsv2_pt_dummy_1234567890",
        langsmith_agent_id="",
        langsmith_project="kairo-api",
        kairo_langsmith_sync_write=True,
    )
    transport = FakeLangSmithTransport()
    bridge = LangSmithBridge(cfg, client=transport, sync_write=True)
    hub = FakeProviderHub(groq_replies={"qwen/qwen3.8-27b": ("Paris.", "stop")})
    app = create_app(
        settings=cfg,
        hub=hub,
        gates=FakeGateBundle(EmbeddingGateScores(p_simple=0.95, simple_passed=True, gates_loaded=True)),
        langsmith_bridge=bridge,
    )
    wrapped = create_trace_store(cfg, langsmith_bridge=bridge)
    assert isinstance(wrapped, LangSmithMirrorStore)

    client = TestClient(app)
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["langsmith"]["enabled"] is True
    assert health.json()["langsmith"]["project"] == "kairo-api"

    resp = client.post("/api/v1/infer", json={"query": "Capital of France?"}, headers={"X-Session-ID": "sess_ui_1"})
    assert resp.status_code == 200
    assert len(transport.batches) == 1
    runs = transport.batches[0]
    names = [r["name"] for r in runs]
    assert runs[0]["outputs"]["plan"] == "P2_FAST_SINGLE"
    assert runs[0]["extra"]["metadata"]["thread_id"] == "sess_ui_1"
    assert "confidence.pre_escalation_gate" in names
    assert "confidence.final_gate" in names


def test_span_tree_to_langsmith_runs_for_stt() -> None:
    sp = TraceSpan(
        span_id="sp_dsp",
        parent_span_id=None,
        trace_id="stt_1",
        component="stt",
        operation="dsp_condition",
        started_at="2026-12-26T20:00:00.005000Z",
        ended_at="2026-12-26T20:00:00.015000Z",
        start_offset_ms=5.0,
        duration_ms=10.0,
        status="ok",
        inputs={"input_bytes": 16000},
        outputs={"duration_s": 1.2, "is_silent": False},
    )
    runs = span_tree_to_langsmith_runs(
        trace_id="stt_1",
        name="kairo.audio.transcribe",
        started_at="2026-12-26T20:00:00.000000Z",
        wall_ms=120.0,
        project_name="kiaro-production",
        session_id="sess_voice_1",
        inputs={"bytes": 16000},
        outputs={"text": "Hello KAIRO"},
        spans=[sp],
        tags=["component:stt"],
    )
    assert len(runs) == 2
    assert runs[0]["name"] == "kairo.audio.transcribe"
    assert runs[0]["extra"]["metadata"]["thread_id"] == "sess_voice_1"
    assert runs[1]["parent_run_id"] == runs[0]["id"]
    assert runs[1]["outputs"]["duration_s"] == 1.2


def test_agent_id_routes_session_name_by_environment() -> None:
    cfg = Settings(
        kairo_env="local",
        langsmith_tracing=True,
        langsmith_api_key="lsv2_pt_dummy_1234567890",
        langsmith_agent_id="kiaro",
        langsmith_project="ignored-default",
    )
    transport = FakeLangSmithTransport()
    bridge = LangSmithBridge(cfg, client=transport, sync_write=True)
    assert bridge.project_name == "kiaro-local"
    assert bridge.resolve_session_name("local") == "kiaro-local"
    assert bridge.resolve_session_name("development") == "kiaro-development"
    assert bridge.resolve_session_name("staging") == "kiaro-staging"
    assert bridge.resolve_session_name("production") == "kiaro-production"
    assert bridge.backend_info()["agent_id"] == "kiaro"

    tr_prod = _sample_trace("Prod smoke")
    tr_prod.environment = "production"
    assert bridge.enqueue_trace(tr_prod) is True
    assert transport.batches[0][0]["session_name"] == "kiaro-production"
