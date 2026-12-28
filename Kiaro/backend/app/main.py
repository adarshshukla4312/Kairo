"""FastAPI application factory for KAIRO."""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.api.routes import build_router
from app.baselines.runners import BaselineRunner
from app.config import BACKEND_DIR, KIARO_DIR, Settings, get_settings
from app.contracts import ComponentEvent
from app.engine.orchestrator import KairoOrchestrator
from app.media.r2_store import create_media_store
from app.providers.hub import GroqPromptGuard, ProviderHub
from app.rag.store import LocalRAGStore
from app.routing.embedding_gates import LocalGateBundle, OnnxCosineGate
from app.security.prompt_guard import CompositePromptGuard, LocalOnnxPromptGuard22M
from app.telemetry.d1_store import create_trace_store
from app.telemetry.langsmith import LangSmithBridge, LangSmithMirrorStore
from app.telemetry.logging import configure_logging, log_event
from app.telemetry.tracing import bind_request_context, new_event_id, new_request_id, trace_span


def _resolve_static_dir(cfg: Settings, explicit: Path | None) -> Path | None:
    """Return built SPA directory containing `index.html`, or None for API-only runs."""
    candidates = [
        explicit,
        cfg.static_dir,
        BACKEND_DIR / "static",
        KIARO_DIR / "frontend" / "dist",
    ]
    for cand in candidates:
        if cand is not None and (cand / "index.html").is_file():
            return cand.resolve()
    return None


def _mount_static_spa(app: FastAPI, static_root: Path) -> None:
    """Serve static frontend assets and SPA fallback while keeping `/api/*` 404 semantics intact."""
    index_file = static_root / "index.html"

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> FileResponse:
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        rel = full_path.lstrip("/")
        if rel:
            candidate = (static_root / rel).resolve()
            if candidate.is_relative_to(static_root) and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index_file)


def create_app(
    *,
    settings: Settings | None = None,
    orchestrator: KairoOrchestrator | None = None,
    baselines: BaselineRunner | None = None,
    trace_store: Any = None,
    media_store: Any = None,
    rag_store: LocalRAGStore | None = None,
    hub: Any = None,
    gates: Any = None,
    langsmith_bridge: LangSmithBridge | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(cfg)
    ls_bridge = langsmith_bridge if langsmith_bridge is not None else LangSmithBridge(cfg)
    media = media_store if media_store is not None else create_media_store(cfg)
    if trace_store is not None:
        store = (
            LangSmithMirrorStore(trace_store, ls_bridge)
            if ls_bridge.enabled and not isinstance(trace_store, LangSmithMirrorStore)
            else trace_store
        )
    else:
        store = create_trace_store(cfg, langsmith_bridge=ls_bridge)
    provider_hub = hub or ProviderHub(cfg)

    if gates is None:
        simple_gate = OnnxCosineGate(cfg.model_cache_dir / "kairo-embed-simple-gate")
        web_gate = OnnxCosineGate(cfg.model_cache_dir / "kairo-embed-web-gate")
        gate_bundle: Any = LocalGateBundle(
            simple_gate=simple_gate,
            web_gate=web_gate,
            simple_threshold=cfg.simple_gate_threshold,
            web_threshold=cfg.web_gate_threshold,
        )
    else:
        gate_bundle = gates

    local_pg = LocalOnnxPromptGuard22M(cfg.model_cache_dir / "prompt-guard-2-22m")
    remote_pg = GroqPromptGuard(provider_hub) if hasattr(provider_hub, "call_prompt_guard") else None
    guard = CompositePromptGuard(
        local_guard=local_pg,
        remote_guard=remote_pg,
        block_threshold=cfg.prompt_guard_block_threshold,
        borderline_threshold=cfg.prompt_guard_borderline_threshold,
    )

    # Do not wire kairo-embed-simple-gate (complexity classifier) as a dense RAG encoder.
    rag = rag_store or LocalRAGStore(cfg.rag_db_path, embed_fn=None)

    orch = orchestrator or KairoOrchestrator(
        hub=provider_hub,
        guard=guard,
        gates=gate_bundle,
        media_store=media,
        rag_store=rag,
        settings=cfg,
    )
    base_runner = baselines or BaselineRunner(
        hub=provider_hub,
        guard=guard,
        sla_ms=cfg.sla_ms,
        compare_large_model=cfg.compare_large_model,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        t0 = time.perf_counter()
        gates_ok = False
        pg_ok = False
        with trace_span("lifecycle", "startup_warmup") as sp:
            if hasattr(gate_bundle, "warmup"):
                gates_ok = bool(gate_bundle.warmup())
            else:
                gates_ok = bool(getattr(gate_bundle, "is_loaded", lambda: False)())
            if local_pg.is_available():
                local_pg.score_text("hello")
                pg_ok = True
            sp.set_attributes(onnx_gates_loaded=gates_ok, prompt_guard_local=pg_ok)
        warmup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        p_status = provider_hub.provider_status() if hasattr(provider_hub, "provider_status") else {}
        rag_docs = len(rag.list_documents()) if hasattr(rag, "list_documents") else 0
        db_counts = store.counts()
        startup_attrs = {
            "env": cfg.resolved_env,
            "log_format": cfg.resolved_log_format,
            "log_to_file": cfg.should_log_to_file,
            "run_tag": cfg.kairo_run_tag.strip(),
            "providers": p_status,
            "onnx_gates_loaded": gates_ok,
            "prompt_guard_local": pg_ok,
            "rag_docs": rag_docs,
            "trace_db_counts": db_counts,
            "telemetry_backend": store.backend_info() if hasattr(store, "backend_info") else {"mode": "sqlite"},
            "media_backend": media.backend_info() if hasattr(media, "backend_info") else {"mode": "memory"},
            "langsmith": ls_bridge.backend_info(),
            "warmup_ms": warmup_ms,
        }
        log_event("lifecycle", "app.startup", duration_ms=warmup_ms, **startup_attrs)
        try:
            store.save_event(
                ComponentEvent(
                    event_id=new_event_id(),
                    created_at=datetime.now(timezone.utc).isoformat(),
                    environment=cfg.resolved_env,
                    run_tag=cfg.kairo_run_tag.strip(),
                    component="lifecycle",
                    operation="startup",
                    status="ok",
                    duration_ms=warmup_ms,
                    attributes=startup_attrs,
                )
            )
        except Exception as exc:
            log_event("lifecycle", "startup_event_persist_failed", level=logging.WARNING, error=str(exc)[:120])
        try:
            yield
        finally:
            if hasattr(orch, "close"):
                orch.close()
            if hasattr(provider_hub, "close"):
                provider_hub.close()
            if hasattr(media, "flush"):
                media.flush(timeout_s=5.0)
            if hasattr(store, "flush"):
                store.flush(timeout_s=5.0)
            ls_bridge.flush(timeout_s=5.0)
            log_event("lifecycle", "app.shutdown", env=cfg.resolved_env, run_tag=cfg.kairo_run_tag.strip())

    app = FastAPI(title="KAIRO Adaptive AI Orchestrator", version="4.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def request_correlation_middleware(request: Request, call_next):
        req_id = (request.headers.get("x-request-id") or "").strip()[:64] or new_request_id()
        session_id = (request.headers.get("x-session-id") or "").strip()[:64]
        client_ip = request.client.host if request.client else ""
        t0 = time.perf_counter()
        with bind_request_context(
            request_id=req_id,
            session_id=session_id,
            environment=cfg.resolved_env,
            run_tag=cfg.kairo_run_tag.strip(),
        ):
            try:
                response = await call_next(request)
            except Exception as exc:
                duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                log_event(
                    "http",
                    "http.unhandled_exception",
                    level=logging.ERROR,
                    duration_ms=duration_ms,
                    exc_info=True,
                    method=request.method,
                    path=request.url.path,
                    client_ip=client_ip,
                    error=f"{type(exc).__name__}: {exc}"[:200],
                )
                raise
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            response.headers["X-Request-ID"] = req_id
            status_code = response.status_code
            if request.url.path == "/healthz" and status_code < 400:
                lvl = logging.DEBUG
            elif status_code >= 500:
                lvl = logging.ERROR
            elif status_code >= 400:
                lvl = logging.WARNING
            else:
                lvl = logging.INFO
            log_event(
                "http",
                "http.request",
                level=lvl,
                duration_ms=duration_ms,
                method=request.method,
                path=request.url.path,
                status_code=status_code,
                client_ip=client_ip,
            )
            return response
    cors_origins = [
        "http://127.0.0.1:3000",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:7860",
        "http://localhost:7860",
        "http://127.0.0.1:10000",
        "http://localhost:10000",
    ]
    if render_url := os.getenv("RENDER_EXTERNAL_URL", "").strip():
        cors_origins.append(render_url.rstrip("/"))
    if extra_origins := os.getenv("CORS_ORIGINS", "").strip():
        cors_origins.extend(o.strip() for o in extra_origins.split(",") if o.strip())

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(
        build_router(
            orchestrator=orch,
            baselines=base_runner,
            trace_store=store,
            media_store=media,
            rag_store=rag,
            hub=provider_hub,
            gates=gate_bundle,
            settings=cfg,
            langsmith_bridge=ls_bridge,
        )
    )

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    if resolved_static := _resolve_static_dir(cfg, static_dir):
        _mount_static_spa(app, resolved_static)
    return app


app = create_app()
