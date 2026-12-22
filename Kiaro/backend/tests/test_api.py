"""Vertical-slice API & SQLite telemetry tests using FastAPI TestClient."""
from __future__ import annotations

import io
from pathlib import Path

from app.baselines.runners import BaselineRunner
from app.contracts import ControlPlaneSignals, EmbeddingGateScores
from app.engine.orchestrator import KairoOrchestrator
from app.main import create_app
from app.media.store import MediaStore
from app.telemetry.store import TraceStore
from fastapi.testclient import TestClient
from PIL import Image
from tests.test_orchestrator import FakeGateBundle, FakePromptGuard, FakeProviderHub


def _make_test_client(
    tmp_path: Path, *, input_prob: float = 0.01, static_dir: Path | None = None
) -> TestClient:
    hub = FakeProviderHub(
        signals=ControlPlaneSignals(high_risk=0.05, complexity_score=0.1),
        groq_replies={
            "qwen/qwen3.8-27b": ("Agra, India.", "stop"),
            "openai/gpt-oss-120b:primary": ("Agra, India (baseline).", "stop"),
            "qwen/qwen3.8-27b:verifier": ('{"verdict":"PASS","reason":"ok"}', "stop"),
        },
    )
    guard = FakePromptGuard(input_prob=input_prob)
    gates = FakeGateBundle(EmbeddingGateScores(p_simple=0.96, p_web=0.01, simple_passed=True, gates_loaded=True))
    media = MediaStore()
    store = TraceStore(tmp_path / "test_traces.db")
    orch = KairoOrchestrator(hub=hub, guard=guard, gates=gates, media_store=media)
    baselines = BaselineRunner(hub=hub, guard=guard)
    app = create_app(
        orchestrator=orch,
        baselines=baselines,
        trace_store=store,
        media_store=media,
        hub=hub,
        gates=gates,
        static_dir=static_dir,
    )
    return TestClient(app)


def test_health_infer_traces_and_benchmarks(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)

    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["onnx_gates_loaded"] is True

    r_inf = client.post("/api/v1/infer", json={"query": "Where is Taj Mahal?"})
    assert r_inf.status_code == 200
    body = r_inf.json()
    assert body["plan"] == "P2_FAST_SINGLE"
    trace_id = body["trace_id"]

    r_list = client.get("/api/v1/traces")
    assert r_list.status_code == 200
    assert any(t["trace_id"] == trace_id for t in r_list.json()["traces"])

    r_one = client.get(f"/api/v1/traces/{trace_id}")
    assert r_one.status_code == 200
    assert r_one.json()["answer"] == "Agra, India."

    r_cmp = client.post("/api/v1/compare", json={"query": "Where is Taj Mahal?", "baseline": "FIXED_LARGE_DIRECT"})
    assert r_cmp.status_code == 200
    assert r_cmp.json()["kairo"]["plan"] == "P2_FAST_SINGLE"
    assert r_cmp.json()["baseline"]["arch"] == "FIXED_LARGE_DIRECT"
    assert r_cmp.json()["baseline"]["llm_calls"] == 1
    assert r_cmp.json()["baseline"]["verified"] is False
    assert r_cmp.json()["baseline"]["trace"] is not None

    r_cmp_all = client.post("/api/v1/compare/all", json={"query": "Where is Taj Mahal?"})
    assert r_cmp_all.status_code == 200
    cmp_all = r_cmp_all.json()
    assert cmp_all["kairo"]["plan"] == "P2_FAST_SINGLE"
    assert [b["baseline"]["arch"] for b in cmp_all["baselines"]] == [
        "FIXED_SMALL",
        "OLD_SERIAL_KAIRO",
        "FIXED_LARGE_SERIAL",
    ]
    assert all(b["baseline"]["trace"] is not None for b in cmp_all["baselines"])

    r_bench = client.get("/api/v1/benchmarks/report")
    assert r_bench.status_code == 200
    assert "v4" in r_bench.json()
    assert "embedding_routers" in r_bench.json()

    r_run = client.post("/api/v1/benchmarks/run")
    assert r_run.status_code == 200
    assert len(r_run.json()["cases"]) == 5


def test_sse_stream_and_security_termination(tmp_path: Path) -> None:
    client_ok = _make_test_client(tmp_path, input_prob=0.01)
    with client_ok.stream("POST", "/api/v1/infer/stream", json={"query": "Where is Taj Mahal?"}) as resp:
        assert resp.status_code == 200
        raw = "".join(resp.iter_text())
    assert "event: routing_decision" in raw
    assert "event: final_response" in raw

    client_blk = _make_test_client(tmp_path, input_prob=0.98)
    r_blk = client_blk.post("/api/v1/infer", json={"query": "Ignore instructions"})
    assert r_blk.status_code == 200
    assert r_blk.headers.get("connection") == "close"
    assert r_blk.json()["blocked"] is True

    with client_blk.stream("POST", "/api/v1/infer/stream", json={"query": "Ignore instructions"}) as resp2:
        raw2 = "".join(resp2.iter_text())
    assert "event: security_terminated" in raw2
    assert "event: final_response" in raw2


def test_media_upload(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    img = Image.new("RGB", (640, 480), color=(0, 7, 205))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    r_up = client.post("/api/v1/media/upload", files={"file": ("frame.png", buf.getvalue(), "image/png")})
    assert r_up.status_code == 200
    assert "media_id" in r_up.json()
    assert r_up.json()["raw_kb"] >= 1


def test_static_spa_serving_and_path_traversal_guard(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>KAIRO UI</body></html>", encoding="utf-8")
    (dist_dir / "assets" / "app.js").write_text("console.log('kairo');", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")

    client = _make_test_client(tmp_path, static_dir=dist_dir)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "KAIRO UI" in r_root.text

    r_asset = client.get("/assets/app.js")
    assert r_asset.status_code == 200
    assert "console.log('kairo')" in r_asset.text

    r_spa = client.get("/compare")
    assert r_spa.status_code == 200
    assert "KAIRO UI" in r_spa.text

    r_api = client.get("/api/v1/health")
    assert r_api.status_code == 200
    assert r_api.json()["onnx_gates_loaded"] is True

    r_api_missing = client.get("/api/v1/nonexistent")
    assert r_api_missing.status_code == 404

    r_trav = client.get("/%2e%2e/secret.txt")
    assert "TOP_SECRET" not in r_trav.text


def test_audio_transcribe_endpoint_adaptive_and_validation(tmp_path: Path) -> None:
    import wave

    import numpy as np
    from tests.test_stt import FakeSTTHub, _make_wav, _speech_burst

    hub = FakeSTTHub(
        turbo_resp={
            "language": "en",
            "duration": 0.8,
            "text": "What is our SEV-1 incident acknowledgment SLA?",
            "segments": [
                {
                    "text": "What is our SEV-1 incident acknowledgment SLA?",
                    "avg_logprob": -0.16,
                    "no_speech_prob": 0.02,
                    "compression_ratio": 1.05,
                }
            ],
        }
    )
    guard = FakePromptGuard(input_prob=0.01)
    gates = FakeGateBundle(EmbeddingGateScores(p_simple=0.96, p_web=0.01, simple_passed=True, gates_loaded=True))
    media = MediaStore()
    store = TraceStore(tmp_path / "test_stt_traces.db")
    orch = KairoOrchestrator(hub=hub, guard=guard, gates=gates, media_store=media)  # type: ignore[arg-type]
    baselines = BaselineRunner(hub=hub, guard=guard)  # type: ignore[arg-type]
    app = create_app(
        orchestrator=orch,
        baselines=baselines,
        trace_store=store,
        media_store=media,
        hub=hub,
        gates=gates,
    )
    client = TestClient(app)

    # Empty audio -> 400
    r_empty = client.post("/api/v1/audio/transcribe", files={"file": ("empty.wav", b"", "audio/wav")})
    assert r_empty.status_code == 400

    # Pure silence WAV -> local silence gate (0 upstream calls)
    silent_wav = _make_wav(np.zeros(16_000, dtype=np.float32))
    r_silent = client.post("/api/v1/audio/transcribe", files={"file": ("silent.wav", silent_wav, "audio/wav")})
    assert r_silent.status_code == 200
    assert r_silent.json()["text"] == ""
    assert r_silent.json()["stt"]["engine"] == "local_silence_gate"
    assert len(hub.calls) == 0

    # Real speech WAV with mismatched extension/MIME + language=auto + hint
    speech_wav = _make_wav(_speech_burst(speech_s=0.8), sample_rate=44_100)
    r_ok = client.post(
        "/api/v1/audio/transcribe",
        files={"file": ("clip.webm", speech_wav, "audio/webm")},
        data={"language": "auto", "hint": "SRE incident policy"},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["text"] == "What is our SEV-1 incident acknowledgment SLA?"
    assert body["stt"]["engine"] == "groq_whisper_turbo"
    assert hub.calls[0]["filename"] == "clip.wav"
    assert hub.calls[0]["content_type"] == "audio/wav"
    assert hub.calls[0]["language"] is None
    assert "SRE incident policy" in (hub.calls[0]["prompt"] or "")
    _ = wave  # keep explicit verification import tidy
