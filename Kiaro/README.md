# KAIRO: Sub-2-second adaptive voice and multimodal inference engine

KAIRO (`KAIRO-SPEC v4`) matches compute, tools, and verification to every query inside a two-second SLA across voice, camera, and text turns. It pairs browser and server speech DSP plus 3-tier adaptive Whisper STT with local INT8 ONNX embedding gates, a local Prompt Guard 2 (`22M`) injection filter, single-trip Cloudflare Clef-Omni 7-signal routing, 3D Value-of-Information (VoI) deadline budgeting, parallel cross-family verification, and a 5-fold cross-validated logistic confidence calibrator.

## Architecture overview

### Voice capture and adaptive STT
- Browser-side `AudioWorklet` capture (`frontend/src/lib/voiceCapture.ts`) records `16 kHz` mono 16-bit PCM WAV with an ~85 Hz high-pass filter, adaptive noise-floor trimming (`240 ms` pre / `300 ms` post pads), `-18 dBFS` RMS normalization, hands-free VAD auto-stop, and hold-to-talk (`Space`) with a `200 ms` release grace window.
- Backend `AdaptiveSTTEngine` (`backend/app/audio/stt.py`) detects audio format from magic bytes, runs NumPy WAV DSP, short-circuits silence locally (`local_silence_gate`, `0` API calls), biases Whisper with live KB titles, filters phantom/looping segments, escalates uncertain clips from Groq `whisper-large-v3-turbo` to `whisper-large-v3`, and falls back to Cloudflare Workers AI if Groq fails.
- `STTTelemetry` (`avg_logprob`, `no_speech_prob`, `compression_ratio`) vetoes uncertain fast-path bypasses in Stage 0, gates live camera frames in `voice_video` mode, stops garbled audio at `0` LLM tokens (`P_STOP_INCOHERENT`), and applies concise plain-speech formatting (`_VOICE_ADDENDUM`) for TTS output.

### Stage 0: Parallel local CPU (~20 ms)
- `kairo-embed-simple-gate` (`BAAI/bge-small-en-v1.5` INT8 ONNX, `32.35 MB`) paired with a `< 0.2 ms` deterministic safety veto routes clear timeless queries straight to `P2_FAST_SINGLE` and skips cloud routing.
- `kairo-embed-web-gate` (`BAAI/bge-small-en-v1.5` INT8 ONNX, `32.35 MB`) triggers speculative `Tavily-fast` search at `t ≈ 20 ms` when it detects live-web intent.
- `Prompt-Guard-2-22M` (local ONNX under `backend/model_cache/prompt-guard-2-22m/`, with Groq `meta-llama/llama-prompt-guard-2-22m` fallback) blocks prompt injections (`p_malicious >= 0.85`) before any router or LLM runs, and re-scans retrieved web and KB snippets before synthesis.

### Stage 1: Single-trip control plane (~250 ms)
- Cloudflare `@cf/cloudflare/clef-omni` scores `high_risk`, `irreducible_ambiguity`, `needs_calc`, `needs_web`, `needs_kb`, `trap_risk`, `complexity`, and conditional multimodal signals (`is_incoherent`, `needs_camera`, `vision_route`) in one HTTP call.
- When `irreducible_ambiguity >= 0.58` with no acute hazard, KAIRO cancels speculative web lookups (`wait=False`) and routes to `P1_VOI_CLARIFY` so it asks before guessing.

### Stage 2: 3D VoI budgeter, parallel race, and tail-hedging
- `openai/gpt-oss-120b (low)` receives at least `560` to `640` `max_completion_tokens`; `qwen/qwen3.8-27b` runs with `reasoning_effort="none"`.
- On high-risk or trap-heavy queries (`P4_SPEC_PARALLEL_VERIFY`), KAIRO runs `gpt-oss-120b` alongside an independent blind cross-family JSON auditor (`qwen/qwen3.8-27b` or `openrouter/deepseek/deepseek-v4.1-flash-1017`) and reconciles both streams in `< 2 ms`.
- Stalled `gpt-oss-120b` calls hedge onto `openai/gpt-oss-20b (low)`, never onto `qwen3.8` during `P4`, so fallback execution keeps both families independent.

### Stage 3: Calibrated confidence and stopping
- A 14-feature logistic calibrator (`bias = +2.0905`, out-of-fold `ECE = 0.0004`, `Brier = 0.0969`) checks calibrated confidence `C_t` against risk-tiered thresholds `tau(R)` and logs full traces to SQLite (`backend/trace_data/traces.db`).

## Directory layout

- `backend/`: FastAPI and Python 3.11 engine, ONNX gates, local tools and KB, provider hub, SQLite store, and `pytest` suite.
- `frontend/`: React, TypeScript, and Tailwind CSS v4 Control Room with the WebGL Kairo Orb, chat dock, live processing capsule, video stage, execution DAG, telemetry inspector, baseline comparator, and benchmarks view.
- `DESIGN.md`: Dark-mode-only obsidian (`#0f0f0f`) and electric cobalt (`#0007cd` / `#638cff`) design system.
- `GLOSSARY.md` and `CODING_STANDARDS.md`: Domain vocabulary and engineering invariants.

## Quickstart

### 1. Environment variables
Copy `.env.example` to `.env` in the repository root (or `Kiaro/.env`) and set `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, and `TAVILY_API_KEY`.

*(Optional)* Export `meta-llama/Llama-Prompt-Guard-2-22M` to local INT8 ONNX:
```powershell
cd backend
.\.venv\Scripts\python.exe scripts/export_prompt_guard_onnx.py
```

### 2. Backend (Python 3.11)
```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

### 3. Frontend (Vite + React + TypeScript)
```powershell
cd frontend
npm install
npm run build
npm run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173/`.

## API endpoints
- `GET /api/v1/health`: ONNX gate status, provider readiness, and live EWMA latency ledger.
- `POST /api/v1/infer`: Synchronous inference that returns a full `TelemetryTrace`.
- `POST /api/v1/infer/stream`: Server-Sent Events (`stage_update`, `node_state`, `routing_decision`, `security_terminated`, `final_response`).
- `POST /api/v1/media/upload` and `POST /api/v1/audio/transcribe`: Pre-captured frame staging and 3-tier adaptive STT (`local_silence_gate` -> Groq `whisper-large-v3-turbo` -> `whisper-large-v3` escalation -> Cloudflare fallback).
- `POST /api/v1/compare`: Live head-to-head comparison against `FIXED_SMALL`, `FIXED_LARGE_DIRECT`, `FIXED_LARGE_SERIAL`, or `OLD_SERIAL_KAIRO`.
- `GET /api/v1/traces` and `GET /api/v1/traces/{trace_id}`: SQLite trace history.
- `GET /api/v1/benchmarks/report` and `POST /api/v1/benchmarks/run`: Saved pipeline and gate metrics plus live 5-lane runner.
