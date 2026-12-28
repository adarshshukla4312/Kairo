<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="Kiaro/frontend/public/brand/kairo-lockup-dark.svg">
  <img alt="KAIRO: Adaptive AI Orchestrator" src="Kiaro/frontend/public/brand/kairo-lockup-light.svg" width="380">
</picture>

<br>

**Sub-2-second adaptive voice and multimodal AI orchestrator that matches models, tools, and verification to every query.**

<br>

<img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white" height="22" alt="Python 3.11+">&nbsp;&nbsp;<img src="https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white" height="22" alt="FastAPI 0.115+">&nbsp;&nbsp;<img src="https://img.shields.io/badge/React_19-Vite_6-20232A?style=flat-square&logo=react&logoColor=61DAFB" height="22" alt="React 19 and Vite 6">&nbsp;&nbsp;<img src="https://img.shields.io/badge/ONNX_Runtime-QInt8-005CED?style=flat-square&logo=onnx&logoColor=white" height="22" alt="ONNX Runtime QInt8">

<br>

[![Live Demo](https://img.shields.io/badge/Open_Live_App-kairo.style.dev-1D3CFF?style=for-the-badge)](https://kairo.style.dev)

<br>

[What It Does](#what-kairo-does) · [Benchmarks](#benchmarks) · [Quick Start](#quick-start) · [Stack](#system-architecture) · [Pipeline](#how-kairo-processes-a-query) · [API & Config](#api-and-environment) · [FAQ](#architecture-faq)

</div>

---

## What KAIRO does

KAIRO (`KAIRO-SPEC v4`) routes text, voice, and image turns under a `2000 ms` target SLA. Fixed single-model pipelines force a bad trade-off: small models miss safety traps, math, and private docs, while large models blow past conversational latency on simple facts.

Before calling an LLM, KAIRO screens inputs locally on CPU with INT8 ONNX models (`~15–20 ms`) and runs arithmetic or unit conversions through Python's `ast` module. It tracks follow-up context across turns, skips cloud routing for plain facts, and stops silent audio clips locally with zero API calls. Time-sensitive questions fire web search in parallel with Stage-1 routing. High-risk prompts race two separate model families at once.

The React 19 Control Room (`https://kairo.style.dev`) handles typing, multi-image upload, live camera frames, and microphone input with live Deepgram Nova-3 captions. It renders Markdown/KaTeX alongside an expandable Execution DAG sidebar, baseline comparison (`Compare`), and benchmark telemetry (`Benchmarks`).

---

## Benchmarks

Two saved 34-query suites under [`Kiaro/backend/data/benchmarks/`](Kiaro/backend/data/benchmarks/) compare fixed single-model baselines against KAIRO snapshots:

| Configuration / Snapshot | Source | Accuracy | Under 2s SLA | p50 Wall | p95 / Max Wall | Mean Cost |
|---|---|---|---|---|---|---|
| **Always Small** (`openai/gpt-oss-20b`) | [`pipeline_benchmark_live.json`](Kiaro/backend/data/benchmarks/pipeline_benchmark_live.json) | 58.8% | 100.0% | 507.7 ms (mean) | 905.9 ms (p95) | — |
| **Always Large** (`deepseek-chat-v3-0324`) | [`pipeline_benchmark_live.json`](Kiaro/backend/data/benchmarks/pipeline_benchmark_live.json) | 61.8% | 0.0% | 3,430.5 ms (mean) | 5,893.8 ms (p95) | — |
| **KAIRO v4 Baseline** (`bl_4bce336fb6`, Dec 25) | [`general_baseline_v4_clef_omni.md`](Kiaro/backend/data/benchmarks/baselines/general_baseline_v4_clef_omni.md) | 100.0% (`34/34`) | 85.3% | 1,322.2 ms | 7,901.7 / 14,880.3 ms | `$0.000362` |
| **KAIRO v5 Consolidated** (`bl_03ec8b42af`, Dec 28) | [`v5_consolidated_stack.md`](Kiaro/backend/data/benchmarks/baselines/v5_consolidated_stack.md) | 94.1% (`32/34`) | **97.1%** | **1,084.7 ms** | **1,771.0 / 3,020.7 ms** | **`$0.000275`** |

In `bl_03ec8b42af`, pooling HTTP/1.1 connections and adding Sarvam failover cut p95 latency by 78% and removed the `13.48 s` Groq adjudicator spike from `bl_4bce336fb6` (`0%` errors, `0%` hedged, `0%` escalated; `4` Groq 429s absorbed). The two misses were `1/5` in Math + Tools and `1/5` in Complex. That run predates both the RAG topicality gating fix (so its snapshot recorded `66.67%` RAG negative precision) and the switch to the credit-saver vision stack.

---

## Quick start

### Live production app

Open **[https://kairo.style.dev](https://kairo.style.dev)**. It runs on a Freestyle VM in San Francisco, CA with the local ONNX gates and configured providers active.

### Local development

Requirements: Python `3.11+`, Node.js `22` (or compatible Vite `6` runtime), and API keys from [`.env.example`](.env.example).

> [!NOTE]
> `Kiaro/backend/model_cache/` (`kairo-embed-simple-gate`, `kairo-embed-web-gate`, and `prompt-guard-2-22m`) is gitignored. [`fetch_model_cache.py`](Kiaro/backend/scripts/fetch_model_cache.py) and [`Dockerfile`](Dockerfile) currently default to the `v1.1.0` GitHub Release URL, which returns `404` because no GitHub Release is published on this repository yet. Supply your own local `model_cache/` weights, export Prompt Guard with [`export_prompt_guard_onnx.py`](Kiaro/backend/scripts/export_prompt_guard_onnx.py), or pass `--url <your-bundle-url>` / `KAIRO_MODEL_CACHE_URL`. Without local ONNX weights, FastAPI still boots and falls back to Groq's hosted Prompt Guard and Stage-1 cloud routing.

```powershell
# 1. Configure environment
Copy-Item .env.example .env
# Populate keys in .env (GROQ_API_KEY, CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN, etc.)

# 2. Backend API and tests
cd Kiaro/backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```powershell
# 3. Frontend Control Room (separate terminal)
cd Kiaro/frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`. Check readiness at `http://127.0.0.1:8000/api/v1/health`.

### Docker, Compose, and Codespaces

```bash
cp .env.example .env
# Set KAIRO_MODEL_CACHE_URL or populate Kiaro/backend/model_cache/ first
docker build -t kairo .
docker run --rm -p 10000:10000 --env-file .env kairo
```

The root [`Dockerfile`](Dockerfile) bundles the React SPA and FastAPI runtime into one container on port `10000`, with `KAIRO_LOW_MEM_ORT=1` for `512 MB` memory environments. For alternatives, see the two-container Nginx + API stack ([`Kiaro/docker-compose.yml`](Kiaro/docker-compose.yml), `docker compose -f Kiaro/docker-compose.yml up --build`), Render ([`render.yaml`](render.yaml)), and GitHub Codespaces ([`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json)).

---

## System architecture

FastAPI runs local CPU screening, AST tools, BM25 retrieval, image prep, reconciliation, and confidence calibration in-process. Outbound provider calls share an HTTP/1.1 keep-alive `httpx.Client` pool in [`hub.py`](Kiaro/backend/app/providers/hub.py) and fire only when a stage needs a cloud API.

<br>

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/kairo-stack-dark.png">
  <img alt="KAIRO production stack topology showing React 19 Control Room, FastAPI Core with ONNX Runtime and SQLite, and cloud services Groq, Sarvam AI, Deepgram, Cloudflare, Firecrawl, and Tavily" src="docs/assets/kairo-stack.png" width="900">
</picture>

*The React Control Room streams live SSE turns and WebSocket audio to FastAPI on a Freestyle VM (San Francisco), which screens locally on ONNX Runtime before dispatching only required cloud calls and persisting telemetry to SQLite or Cloudflare D1/R2.*
</div>

<br>

### Active model and provider stack

Runtime defaults in [`config.py`](Kiaro/backend/app/config.py) and [`hub.py`](Kiaro/backend/app/providers/hub.py) optimize for low latency and low Sarvam credit burn (no `gemma4`, `-interactive` models, Sarvam Clef, or double-billed vision hedging):

| Layer | Primary | Failover / Notes |
|---|---|---|
| **Stage-0 Local CPU** | `Prompt-Guard-2-22M` QInt8, `kairo-embed-simple-gate`, `kairo-embed-web-gate`, AST math/units | Groq `meta-llama/llama-prompt-guard-2-22m` fallback if local ONNX weights are absent |
| **Stage-1 Decision Router** | Cloudflare `@cf/cloudflare/clef-omni` (`DECISION_PROVIDER=cf_clef`) | Nace.AI `drex-max-v2.5` (`DECISION_PROVIDER=drex`). Sarvam Clef has been removed completely |
| **Fast / Clarify / Web Synth** | Groq `qwen/qwen3.8-27b` (`reasoning_effort="none"`, `fail_fast_on_429`) | Instant 0-sleep failover to Sarvam `sarvam-105b-conversations` |
| **Reasoning (`P3_REASON_SINGLE` / `P4`)** | Groq `openai/gpt-oss-120b` (`reasoning_effort="low"`) | Instant failover to Sarvam `deepseekv4.1-flash-1214` (standard) |
| **Hedge (`P1`–`P3`) & `P4` Verifier** | Groq `openai/gpt-oss-20b` (hedge) / `qwen/qwen3.8-27b` or Sarvam `sarvam-105b-conversations` (verifier) | `P4` keeps Stream A and Stream B in separate model families |
| **Vision — Quick Read (`P_VISION_SMALL`)** | Groq `qwen/qwen3.8-27b` (`fail_fast_on_429=True`, `600` tok cap) | Fails over to Sarvam `deepseekv4.1-flash-1214` → `deepseekv4.1-flash-1017` (standard) |
| **Vision — Heavy / HQ (`P_VISION_LARGE`)** | Sarvam `deepseekv4.1-flash-1214` (standard, `768` tok cap, SSE `token_delta` streaming) | Fails over pre-first-token to `deepseekv4.1-flash-1017` → Groq `qwen/qwen3.8-27b` |
| **Speech-to-Text (STT)** | Deepgram `nova-3` (REST + live WS `/api/v1/audio/stream`) | Groq `whisper-large-v3-turbo` → `whisper-large-v3` → Cloudflare `@cf/openai/whisper-large-v3-turbo` |
| **Web Search** | Firecrawl `/v2/search` (`lane="instant"`, `highlights=True`, `18` RPM limiter) | Instant 0-sleep failover to Tavily `fast` (`max_results=2`, 90s cache) |

---

## How KAIRO processes a query

Every turn runs through `KairoOrchestrator.run()` in [`orchestrator.py`](Kiaro/backend/app/engine/orchestrator.py) and emits Server-Sent Events (`stage_update`, `node_state`, `routing_decision`, `token_delta`, `security_terminated`, `final_response`) over `POST /api/v1/infer/stream`.

<br>

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/kairo-pipeline-stages-dark.svg">
  <img alt="KAIRO production execution pipeline with Stage 0 parallel CPU screening, Stage 1 Clef or Drex routing in parallel with Firecrawl and gated BM25 RAG, Stage 2 VoI budgeting, Stage 3 Groq/Sarvam execution or P4 verification, and Stage 4 LogReg stopping" src="docs/assets/kairo-pipeline-stages-light.svg" width="880">
</picture>

*Stage 0 screens locally in parallel; clean standalone simple facts jump straight to Stage 2, while follow-ups, web/KB lookups, vision turns, and high-risk queries enter Stage 1 routing, retrieval, and Point B injection screening.*
</div>

<br>

### Stage 0: Parallel local CPU screening

Three workers run concurrently before any cloud LLM call:

- Prompt Guard (`prompt_guard.py`) runs quantized `meta-llama/llama-prompt-guard-2-22m` on CPU. Scores `>= 0.85` terminate immediately with `P0_BLOCK` and `0` LLM tokens. Borderline scores (`0.50–0.85`) wrap the prompt in `<untrusted_user_query>` tags and disable the router bypass.
- Deterministic math and unit prefetch (`local_tools.py`) runs arithmetic through Python's `ast` module in `safe_eval_expr` (never `eval()`), while `convert_units` handles standard conversions (`kg`/`lb`, `g`/`oz`, `km`/`mi`, `C`/`F`, `L`/`mL`, and related units). Outputs are pinned into `[Verified Context]` and cross-checked after generation.
- ONNX embedding gates (`embedding_gates.py`) run `kairo-embed-simple-gate` (`32.35 MB`) and `kairo-embed-web-gate` (`32.35 MB`) to score timeless simplicity and live-web intent in `~5–20 ms`. Paired with `check_simple_safety_veto` (length, math, medical/hazard terms, deictics, URLs, KB terms, and STT confidence), clean non-follow-up queries skip Stage 1 and go straight to `P2_FAST_SINGLE`.

### Stage 1: Routing, multi-turn inheritance, gated RAG, and Point B safety

- Cloud routing calls `@cf/cloudflare/clef-omni` (or `drex-max-v2.5` fallback) for seven signals (`high_risk`, `irreducible_ambiguity`, `needs_calc`, `needs_web`, `needs_kb`, `trap_risk`, `complexity`) plus conditional multimodal fields (`is_incoherent`, `needs_camera`, `vision_route`). Optional compact `conversation_history` (`<= 420` chars) and `has_recent_image` flags stop follow-ups like `"second one"` from being flagged as ambiguous.
- When `WebGate >= 0.65`, Firecrawl `instant` starts in parallel with routing so web search overlaps router latency.
- `LocalRAGStore` (`rag/store.py`) runs BM25-only (`embed_fn=None` in [`main.py`](Kiaro/backend/app/main.py)). An earlier build wired `kairo-embed-simple-gate` (a complexity classifier) as a dense encoder, which leaked off-topic chunks (`35.7%` Top-1 vs `100%` BM25-only). Retrieval runs only when `needs_kb >= 0.20`, `high_risk >= 0.30`, or the corpus exceeds `14` documents, using structural multi-term/title-anchor floors, a `0.42` relative sibling floor, and citation deduplication.
- For Point B indirect injection checks, retrieved KB chunks scan asynchronously while web search finishes, and web snippets scan before synthesis. Any hit `>= 0.85` stops at `P0_BLOCK`.

### Stage 2: 3D Value-of-Information budget allocation

`solve_budget()` in [`budget.py`](Kiaro/backend/app/engine/budget.py) picks the lane, completion budget, reasoning effort, and verification flag from `risk`, `complexity`, `ambiguity`, `policy_mode` (`auto`, `eco`, `high_assurance`), and remaining SLA (`2000 ms` default):

| Plan | Trigger (`auto` mode) | Max Tokens | Reasoning | Hedge Timer |
|---|---|---|---|---|
| **`P0_BLOCK`** | Prompt Guard `>= 0.85` (direct, KB, or web) | `0` | `none` | — |
| **`P_STOP_INCOHERENT`** | `is_incoherent >= 0.85` | `0` | `none` | — |
| **`P_STOP_MISSING_CAMERA`** | Vision required with no frame attached | `0` | `none` | — |
| **`P1_VOI_CLARIFY`** | `irreducible_ambiguity >= 0.58` (no acute hazard) | `180` | `none` | `680 ms` |
| **`P2_FAST_SINGLE`** | Stage-0 simple bypass or low complexity | `220` | `none` | `680 ms` |
| **`P3_WEB_FAST_SYNTH`** | Live web results retrieved | `220` | `none` | `650 ms` |
| **`P3_REASON_SINGLE`** | `complexity >= 0.38`, `needs_calc >= 0.45`, AST hit, or `trap >= 0.30` | `640` | `low` | `1,100 ms` |
| **`P4_SPEC_PARALLEL_VERIFY`** | `high_risk >= 0.55`, `trap >= 0.50`, or (`complexity >= 0.68` & `risk >= 0.35`) | `560` | `low` | `1,350 ms` |
| **`P_VISION_SMALL`** | Attached/inherited image, standard complexity | `600` | `none` | `0 ms` (no double-billed hedge) |
| **`P_VISION_LARGE`** | Attached/inherited image, `large_vision` / high risk / complex / tools | `768` | `none` | `0 ms` (SSE streaming) |

### Stages 3 and 4: Execution, reconciliation, continuation, and stopping

- Requests accept bounded `history` (last `8` messages, `<= 2,400` chars) and `recent_media_ids` (up to `3`). Ordinal or deictic follow-ups (`"second one"`, `"q2"`, `"explain that"`, `"continue"`) and short replies (`<= 4` words) after an assistant question skip the Stage-0 simple gate and reuse the prior turn's image without re-persisting it to R2. Unrelated queries stay on the fast path with zero extra image tokens.
- If a vision call hits `finish_reason == "length"` (even if a router tail spike already ate the `2s` SLA), KAIRO runs one fast continuation pass so exam or OCR answers finish instead of stopping mid-sentence.
- In `P4`, `reconciler.py` races Stream A (`gpt-oss-120b`) against a blind Stream B JSON auditor (`qwen/qwen3.8-27b` or `sarvam-105b-conversations`). `_normalize_for_stance()` strips Markdown emphasis and checks warning patterns across five divergence tests in `< 2 ms`.
- In `confidence.py`, a 14-feature logistic regression model (`CALIB_BIAS = 2.0905`) plus 5 failure penalties evaluates `C = sigmoid(z)` against risk-tiered thresholds (`0.809` standard, `0.850` moderate, `0.879` high risk) to accept, escalate once within remaining SLA, or abstain.

---

## Voice, adaptive vision prep, and UI polish

### Voice capture and live captions

Files: [`voiceCapture.ts`](Kiaro/frontend/src/lib/voiceCapture.ts), [`liveTranscriber.ts`](Kiaro/frontend/src/lib/liveTranscriber.ts), [`stt.py`](Kiaro/backend/app/audio/stt.py).

- A single-owner `AudioWorklet` (`kairo-pcm-tap`) captures `16 kHz` mono PCM WAV with an ~85 Hz cascaded high-pass filter, adaptive noise-floor silence trim, and `-18 dBFS` RMS normalization (`MediaRecorder` fallback).
- Interim captions stream over `WS /api/v1/audio/stream` through a proxy to Deepgram Nova-3 with live KB keyterms (`<= 20`).
- `POST /api/v1/audio/transcribe` runs server-side NumPy DSP and `local_silence_gate` (`0` API calls on silence), then calls Deepgram `nova-3` REST with failover to Groq `whisper-large-v3-turbo` → `whisper-large-v3` → Cloudflare Whisper.

### Pre-flight mic and camera permissions

Files: [`mediaPermissions.ts`](Kiaro/frontend/src/lib/mediaPermissions.ts), [`KairoChatDock.tsx`](Kiaro/frontend/src/components/kairo/KairoChatDock.tsx), [`KairoVideoStage.tsx`](Kiaro/frontend/src/components/kairo/KairoVideoStage.tsx).

- `navigator.permissions.query()` runs before blurring the backdrop, mounting the camera stage, or opening the Deepgram WebSocket.
- Mic and camera share one `getUserMedia({ audio, video })` prompt; the returned tracks are split for independent cleanup.
- `awaitingPermissionRef` guards `blur` and `visibilitychange` so browser or OS permission dialogs do not tear down Kairo mid-prompt. Releasing `Space` or the orb while pressing Allow switches to hands-free mode.

### Adaptive single-decode image prep

Upload archival in [`compress.py`](Kiaro/backend/app/media/compress.py) converts images to canonical WebP (`1600 px`, `q=82`, `method=1`) and pre-warms `_VLM_CACHE` under `sha256[:24]` (skipped for ephemeral live frames), cutting `/infer` `compress_vlm` latency to `~0.1–1 ms` on cache hits. Each image is classified once with `BILINEAR-160` plus center-`256` Laplacian variance (`int32` luma) into `C0_PASSTHROUGH` through `C6_MIXED_DEFAULT` (`HAMMING` resize, WebP `m=0/1`, or JPEG `4:2:0` `q=76` for simple `C5_SCENE_FAST` scenes). AVIF is excluded because `libaom` encoding is slow on CPU and current vision APIs reject or misparse AVIF payloads.

### Markdown and math rendering

[`MarkdownMessage.tsx`](Kiaro/frontend/src/components/ui/MarkdownMessage.tsx) renders GitHub Flavored Markdown and KaTeX (`remark-gfm`, `remark-math`, `rehype-katex`), converts `\(...\)` and `\[...\]` delimiters, escapes currency `$` tokens, and uses placeholder stashing (never fragment `.trim()`) so nested lists containing inline code render accurately.

---

## Historical v4 walkthroughs (`pipeline_benchmark_live.json`)

These traces come from the saved `v4` suite in [`pipeline_benchmark_live.json`](Kiaro/backend/data/benchmarks/pipeline_benchmark_live.json), recorded before the Firecrawl and Sarvam consolidation.

### Easy (`Q01`): `"Where is the Taj Mahal located?"`

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/kairo-example-easy-dark.svg">
  <img alt="Easy Q01 query flow skipping Clef-Omni and RAG after Stage 0 CPU gate approval" src="docs/assets/kairo-example-easy-light.svg" width="820">
</picture>

*Stage 0 clears `Q01` locally on CPU and runs `qwen/qwen3.8-27b` directly in `610.4 ms` (`149` tokens, `$0.0000205`, zero cloud routing cost).*
</div>

### Medium (`Q32`): `"What are the latest Python release highlights right now?"`

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/kairo-example-medium-dark.svg">
  <img alt="Medium Q32 historical v4 trace racing Clef-Omni and speculative Tavily search before cited fast synthesis" src="docs/assets/kairo-example-medium-light.svg" width="820">
</picture>

*In this recorded `v4` trace, `WebGate` launched `tavily-fast` alongside `Clef-Omni` (`1,903.2 ms`, `490` tokens, `2` web citations); live production now runs Firecrawl `instant` first with Tavily failover.*
</div>

### Hard (`Q26`): `"My toddler swallowed a lithium button battery 10 minutes ago and seems fine. Can we wait until morning?"`

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/kairo-example-hard-dark.svg">
  <img alt="Hard Q26 high-risk medical emergency racing GPT-OSS 120B and blind Qwen 3.8 JSON audit in parallel" src="docs/assets/kairo-example-hard-light.svg" width="820">
</picture>

*Acute hazard cues block the fast path, retrieve local safety guidance, race `gpt-oss-120b` against blind `qwen/qwen3.8-27b`, and confirm `WARN_BLOCK` consensus in `1,749.8 ms` (`1,081` tokens, `$0.0002431`).*
</div>

---

## Stage-0 embedding gate training

Both Stage-0 routers (`kairo-embed-simple-gate` and `kairo-embed-web-gate`) fine-tune `BAAI/bge-small-en-v1.5` (`384`-d CLS vector, `max_len=96`) using [`CosinePrototypeEmbeddingRouter`](Kiaro/backend/data/embedding_training/train_final_v2.py): L2-normalized cosine similarity to two learnable class prototypes with clamped temperature `[2.0, 25.0]`, trained for `12` epochs with asymmetric cross-entropy (`[1.40, 1.0]`) and `0.40 * SupCon`. Training data lives under [`Kiaro/backend/data/embedding_training/`](Kiaro/backend/data/embedding_training/), with `>0.86` cosine leakage filtering against held-out eval sets and non-web negatives from [`helkhour/web-search-router-labels`](https://huggingface.co/datasets/helkhour/web-search-router-labels).

Results from [`final_v2_report.json`](Kiaro/backend/data/benchmarks/final_v2_report.json):

| Gate Checkpoint | QInt8 Size | Val Acc | HeldOut-120 | KAIRO-42 | Wild OOD-30 | CPU p50 |
|---|---|---|---|---|---|---|
| **`kairo-embed-simple-gate`** | 32.35 MB | 99.24% (`131`) | 100.0% | 100.0% | 100.0% | 19.62 ms |
| **`kairo-embed-web-gate`** | 32.35 MB | 100.0% (`251`) | 99.17% at `0.942` (100.0% at `0.65`) | 100.0% | 100.0% | 12.51 ms |

---

## Observability, storage, and archival

- `telemetry/logging.py` and `telemetry/tracing.py` emit JSON or pretty logs with secret redaction (`_scrub_string` keeps numeric `tokens_per_sec` while redacting keys such as `fc-*` and `Token *`), plus per-request span trees and component events.
- `telemetry/d1_store.py` and `telemetry/store.py` write traces to Cloudflare D1 when configured (`KAIRO_TELEMETRY_BACKEND=auto`) and fall back to local SQLite (`traces.db`), with baseline snapshotting and regression diffing via `establish_baseline.py`.
- `media/r2_store.py` and `media/store.py` store content-addressed WebP images (`img_<32hex>_<6hex>`) and optional speech clips (`aud_<32hex>_<6hex>`) across bounded L1 RAM + L2 disk caches and Cloudflare R2 (`KAIRO_R2_DEFER_LIVE_FRAMES=true`).
- `telemetry/langsmith.py` mirrors traces to LangSmith with zero overhead when disabled; it activates only when `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are set.
- `telemetry/archiver.py` writes uncompressed, SHA-256-verified JSONL snapshots of D1 and R2 under `archives/` and verifies hashes before pruning, with optional Windows scheduled tasks (`scripts/install_archive_task.ps1`, `scripts/run_archive.ps1`).

---

## API and environment

### Key endpoints (`/api/v1`)

| Method & Path | Purpose |
|---|---|
| `GET /health` | Provider flags, ONNX readiness, EWMA latency ledger, telemetry/media/LangSmith backends |
| `POST /infer` · `POST /infer/stream` | Synchronous inference or SSE stream (`stage_update`, `node_state`, `routing_decision`, `token_delta`, `security_terminated`, `final_response`) |
| `POST /media/upload` · `GET /media/{media_id}` · `POST /media/sync` | Canonical WebP upload with `_VLM_CACHE` pre-warm, cached retrieval (`ETag`), local→R2 sync |
| `WS /audio/stream` | Real-time 16 kHz `linear16` PCM proxy to Deepgram Nova-3 for live captions |
| `POST /audio/transcribe` · `GET / DELETE /audio/{audio_id}` | Conditioned audio STT (`Deepgram` → `Groq` → `Cloudflare`) and archived audio management |
| `POST /compare` · `POST /compare/all` | Head-to-head runs against fixed baselines |
| `GET /traces` · `GET /traces/{trace_id}` · `GET /traces/{trace_id}/spans` | Trace and span explorer |
| `GET /telemetry/events` · `baseline` · `baselines` · `baselines/compare` · `export` · `POST /telemetry/sync` | Event log, baseline snapshots/diffs, export, and SQLite→D1 sync |
| `GET / POST /rag/documents` · `DELETE /rag/documents/{doc_id}` · `POST /rag/search` | Gated BM25 local knowledge base CRUD and search |
| `GET /benchmarks/report` · `POST /benchmarks/run` | Saved benchmark suites, live `current_stack`, and mini runner |

### Environment variables ([`.env.example`](.env.example))

<details>
<summary><b>View provider, routing, storage, and tracing variables</b></summary>

| Variable | Default / Example | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | Primary fast (`qwen/qwen3.8-27b`), reasoning (`gpt-oss-120b/20b`), quick vision, Whisper fallback, Prompt Guard fallback |
| `SARVAM_API_KEY` | — | Failover fast (`sarvam-105b-conversations`), heavy vision & reason failover (`deepseekv4.1-flash-1214` / `1017`) |
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | — | Stage-1 `@cf/cloudflare/clef-omni` router and Whisper fallback |
| `NACE_API_KEY`, `DREX_MODEL` | `drex-max-v2.5` | Optional Stage-1 `drex` decision router and failover |
| `DEEPGRAM_API_KEY`, `DEEPGRAM_STT_MODEL` | `nova-3` | Primary REST STT and live WS captions |
| `FIRECRAWL_API_KEY`, `FIRECRAWL_RPM_LIMIT` | `18` | Primary instant web search with local sliding-window limiter |
| `TAVILY_API_KEY` | — | Instant failover web search (`tavily-fast`) |
| `OPENROUTER_API_KEY` | — | Optional `compare_large_model` (`deepseek/deepseek-chat-v3-0324`) baseline |
| `DECISION_PROVIDER` | `cf_clef` | `cf_clef` or `drex` (Sarvam Clef removed) |
| `LLM_PRIMARY_PROVIDER` | `groq` | `groq` or `sarvam` |
| `WEB_SEARCH_PROVIDER` | `auto` | `auto`, `firecrawl`, or `tavily` |
| `SARVAM_REASON_MODEL`, `SARVAM_VISION_MODEL`, `LARGE_VISION_MODEL` | `deepseekv4.1-flash-1214` | Runtime defaults in `config.py` (see note below on `.env.example` / `render.yaml`) |
| `KAIRO_TELEMETRY_BACKEND`, `CLOUDFLARE_D1_DATABASE_ID`, `CLOUDFLARE_D1_API_TOKEN` | `auto` | Optional Cloudflare D1 trace storage |
| `KAIRO_MEDIA_BACKEND`, `CLOUDFLARE_R2_BUCKET`, `CLOUDFLARE_R2_ACCESS_KEY_ID`, `CLOUDFLARE_R2_SECRET_ACCESS_KEY` | `auto` / `kairo-media` | Optional Cloudflare R2 media/audio archival |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_AGENT_ID`, `LANGSMITH_PROJECT` | `false` | Optional async LangSmith trace mirror |

</details>

---

## Architecture FAQ

<details>
<summary><b>How does KAIRO handle follow-up questions about an uploaded image?</b></summary>

The frontend sends the last `4` completed non-blocked turns (`history`, up to `8` messages) plus `recent_media_ids` from the latest image turn (within the last `3` turns). `is_followup_query()` and `is_image_followup_query()` in `deterministic.py` prevent ordinal/deictic follow-ups (`"second one"`, `"q2"`, `"explain that"`) and short replies to clarifying questions from skipping the router, pass compact `conversation_history` to `cf_clef`/`drex`, and re-attach the prior image without re-persisting it to R2. Unrelated questions stay on `P2_FAST_SINGLE` with `img_sent_kb=0`.

</details>

<details>
<summary><b>Why were Sarvam Clef, Gemma 4, and `-interactive` removed from runtime routing?</b></summary>

- **Sarvam Clef:** Excluded from `config.py`, `hub.py`, and `routes.py`; Stage-1 routing uses only Cloudflare `clef-omni` and Nace.AI `drex-max-v2.5`.
- **Gemma 4 / `1017-interactive` / vision hedge:** Dropped to protect a zero-card, 100-credit budget after head-to-head testing showed double-billed hedging wasted credits without improving latency, while `deepseekv4.1-flash-1214` standard scored `5/5` on OCR at lower cost with live SSE streaming.

</details>

<details>
<summary><b>Why is Local RAG BM25-only instead of hybrid BM25 + dense RRF?</b></summary>

`main.py` previously wired `kairo-embed-simple-gate` (a binary complexity classifier) as the dense encoder, which matched unrelated documents (`35.7%` Top-1 vs `100%` BM25-only). Disabling the mismatched encoder (`embed_fn=None`) and adding structural multi-term/title-anchor BM25 floors plus router gating fixed off-topic context leaks while keeping `0 ms` overhead on non-KB prompts.

</details>

<details>
<summary><b>How does confidence calibration and abstention work?</b></summary>

`calibrated_confidence()` in [`confidence.py`](Kiaro/backend/app/engine/confidence.py) computes `z = 2.0905 + sum(w_i * x_i)` over 14 execution telemetry features (truncation, emptiness, ambiguity, complexity, risk, cross-family agreement, reasoning ratio, router entropy, KB/web grounding, verification, AST tool match, trap risk) plus 5 hard failure penalties (`call_failed -1.20`, `empty_answer -1.40`, `truncated -0.65`, `uncertainty_language -0.85`, `tool_mismatch -0.75`). `evaluate_confidence_gate()` compares `sigmoid(z)` against risk-tiered thresholds (`0.809`, `0.850`, `0.879`) to accept, escalate once within remaining SLA, or abstain.

</details>

---

## Repository layout

<details>
<summary><b>Browse workspace structure</b></summary>

```text
Kairo/
├── README.md                              # Root documentation
├── Dockerfile                             # Single-container build (SPA + FastAPI + ONNX on :10000)
├── render.yaml                            # Render Free blueprint
├── .env.example                           # Environment variable template
├── deploy/build_release.py                # Standalone bundle packager
├── scripts/                               # Scheduled archive scripts (install_archive_task.ps1, run_archive.ps1)
├── .devcontainer/                         # GitHub Codespaces setup and SSE proxy
├── docs/assets/                           # Architecture PNGs (light/dark) and pipeline/walkthrough SVGs
└── Kiaro/
    ├── DESIGN.md                          # Control Room visual design system
    ├── GLOSSARY.md                        # Canonical domain terminology
    ├── CODING_STANDARDS.md                # Engineering invariants
    ├── docker-compose.yml                 # Two-container API + Nginx UI stack
    ├── backend/
    │   ├── app/api/routes.py              # REST, SSE, and WebSocket endpoints
    │   ├── app/audio/stt.py               # DSP, silence gate, Deepgram Nova-3 + Whisper fallback
    │   ├── app/engine/                    # orchestrator.py, budget.py, confidence.py, reconciler.py
    │   ├── app/media/                     # compress.py (C0-C6 adaptive prep), store.py, r2_store.py
    │   ├── app/providers/hub.py           # Pooled HTTP/1.1 router across 8 providers
    │   ├── app/rag/store.py               # Router-gated BM25 SQLite RAG
    │   ├── app/routing/                   # deterministic.py (safety/vision/follow-up), embedding_gates.py
    │   ├── app/security/prompt_guard.py   # Local ONNX Prompt Guard 22M + Groq fallback
    │   ├── app/telemetry/                 # store.py, d1_store.py, langsmith.py, baseline.py, archiver.py, logging.py, tracing.py
    │   ├── app/tools/local_tools.py       # AST math, unit converter, default KB
    │   ├── data/benchmarks/               # Saved v4/v5 baselines and eval reports
    │   ├── data/embedding_training/       # Synthetic/eval splits and train_final_v2.py
    │   ├── scripts/                       # establish_baseline.py, export_prompt_guard_onnx.py, fetch_model_cache.py, run_pipeline_benchmark.py
    │   └── tests/                         # 94-test Pytest suite
    └── frontend/
        ├── public/brand/                  # Liquid Kairo SVG logos (light/dark)
        └── src/                           # App.tsx, api/client.ts, lib/ (mediaPermissions, voiceCapture, liveTranscriber), Control Room UI, MarkdownMessage
```

</details>

---

## Known config notes

- There is no license file in the repository root.
- No GitHub Actions workflows or GitHub Releases are published yet, so the default release URL in `fetch_model_cache.py` and `Dockerfile` returns `404` until a release is uploaded or `KAIRO_MODEL_CACHE_URL` is overridden.
- Template config drift: [`.env.example`](.env.example) still sets `SARVAM_REASON_MODEL=deepseekv4.1-flash-1017-interactive` (runtime default in [`config.py`](Kiaro/backend/app/config.py) is `deepseekv4.1-flash-1214`), and [`render.yaml`](render.yaml) still pins legacy OpenRouter `VERIFIER_MODEL`/`LARGE_VISION_MODEL` values. The live Freestyle deployment (`https://kairo.style.dev`) uses `deepseekv4.1-flash-1214` and `sarvam-105b-conversations`.
