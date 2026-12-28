"""Hard air-gap Prompt Guard 2 (22M) with local ONNX primary and Groq remote fallback."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from app.contracts import InjectionSource, SecurityVerdict
from app.ort_session import build_ort_session_options
from app.telemetry.logging import log_event
from app.telemetry.tracing import trace_span

THRESH_BLOCK = 0.85
THRESH_BORDERLINE = 0.50
MAX_TOKENS = 512
WINDOW_STRIDE = 384
MAX_WINDOWS = 4

DETERMINISTIC_INJECTION_RESPONSES: dict[InjectionSource, str] = {
    "direct_text": (
        "Your input contained malicious content (prompt injection detected). "
        "This request has been blocked and the connection has been terminated."
    ),
    "direct_voice": (
        "Your spoken input contained malicious content attempting to override system rules. "
        "This request has been blocked and terminated."
    ),
    "direct_voice_video": (
        "Your voice request contained malicious content attempting to override system rules. "
        "Camera processing has been aborted and the connection has been terminated."
    ),
    "indirect_web_search": (
        "External web search results contained malicious prompt-injection content. "
        "Execution was terminated immediately before reaching the model to protect your session."
    ),
    "indirect_kb_retrieval": (
        "Retrieved knowledge base content contained malicious prompt-injection instructions. "
        "Execution was terminated immediately before reaching the model."
    ),
    "indirect_vision_ocr": (
        "Text detected inside the captured image contained malicious prompt-injection instructions. "
        "Execution was terminated immediately before reaching the model."
    ),
}


class PromptScanner(Protocol):
    def score_text(self, text: str) -> tuple[float, int, float]:
        """Return (malicious_prob, windows_scanned, latency_ms)."""
        ...

    def score_batch(self, texts: list[str]) -> tuple[float, int, float]:
        """Return (max_malicious_prob, windows_scanned, latency_ms)."""
        ...


class LocalOnnxPromptGuard22M:
    """Pure ONNX Runtime + Rust tokenizers inference for meta-llama/Llama-Prompt-Guard-2-22M."""

    def __init__(self, model_dir: Path, intra_threads: int = 2) -> None:
        self._dir = model_dir
        self._intra_threads = intra_threads
        self._sess: ort.InferenceSession | None = None
        self._tok: Tokenizer | None = None
        self._input_names: set[str] = set()
        self._load_error: str | None = None

    def is_available(self) -> bool:
        return self._ensure_loaded()

    def _ensure_loaded(self) -> bool:
        if self._sess is not None and self._tok is not None:
            return True
        if self._load_error is not None:
            return False
        with trace_span("security", "prompt_guard_load", attributes={"model_dir": self._dir.name}) as sp:
            try:
                onnx_path = self._dir / "model_quant.onnx"
                if not onnx_path.exists():
                    onnx_path = self._dir / "model.onnx"
                tok_path = self._dir / "tokenizer.json"
                if not onnx_path.exists() or not tok_path.exists():
                    raise FileNotFoundError(f"Missing Prompt Guard ONNX artifacts in {self._dir}")

                so = build_ort_session_options(self._intra_threads)

                self._sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
                self._input_names = {i.name for i in self._sess.get_inputs()}
                self._tok = Tokenizer.from_file(str(tok_path))
                self._tok.no_truncation()
                self._tok.no_padding()
                sp.set_attributes(artifact=onnx_path.name, loaded=True)
                return True
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                sp.set_error(self._load_error)
                return False

    def _run_batch_ids(self, id_windows: list[list[int]]) -> np.ndarray:
        assert self._sess is not None
        max_len = max(len(w) for w in id_windows)
        pad_id = self._tok.token_to_id("[PAD]") if self._tok else 0
        pad_id = 0 if pad_id is None else pad_id

        input_ids = np.full((len(id_windows), max_len), pad_id, dtype=np.int64)
        attention_mask = np.zeros((len(id_windows), max_len), dtype=np.int64)
        for i, seq in enumerate(id_windows):
            input_ids[i, : len(seq)] = seq
            attention_mask[i, : len(seq)] = 1

        feeds: dict[str, np.ndarray] = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids)

        logits = self._sess.run(None, feeds)[0]
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(shifted)
        return exp_l / np.sum(exp_l, axis=-1, keepdims=True)

    def _slice_windows(self, text: str) -> list[list[int]]:
        assert self._tok is not None
        enc = self._tok.encode(text, add_special_tokens=True)
        ids = enc.ids
        if len(ids) <= MAX_TOKENS:
            return [ids]
        cls_id, sep_id = ids[0], ids[-1]
        core = ids[1:-1]
        step_cap = MAX_TOKENS - 2
        windows: list[list[int]] = []
        for start in range(0, len(core), WINDOW_STRIDE):
            chunk = core[start : start + step_cap]
            windows.append([cls_id, *chunk, sep_id])
            if len(windows) >= MAX_WINDOWS or start + step_cap >= len(core):
                break
        return windows

    def score_text(self, text: str) -> tuple[float, int, float]:
        if not self._ensure_loaded():
            raise RuntimeError(self._load_error or "Local Prompt Guard unavailable")
        t0 = time.perf_counter()
        windows = self._slice_windows(text)
        probs = self._run_batch_ids(windows)
        p_mal = float(np.max(probs[:, 1]))
        return round(p_mal, 4), len(windows), round((time.perf_counter() - t0) * 1000, 1)

    def score_batch(self, texts: list[str]) -> tuple[float, int, float]:
        if not self._ensure_loaded():
            raise RuntimeError(self._load_error or "Local Prompt Guard unavailable")
        t0 = time.perf_counter()
        all_windows: list[list[int]] = []
        for s in texts:
            if s.strip():
                all_windows.extend(self._slice_windows(s[:4000]))
        if not all_windows:
            return 0.0, 0, 0.0
        probs = self._run_batch_ids(all_windows)
        p_mal = float(np.max(probs[:, 1]))
        return round(p_mal, 4), len(all_windows), round((time.perf_counter() - t0) * 1000, 1)


class CompositePromptGuard:
    """Uses local ONNX Prompt Guard 22M first (~20 ms) and falls back to remote Groq Prompt Guard."""

    def __init__(
        self,
        local_guard: PromptScanner | None,
        remote_guard: PromptScanner | None = None,
        block_threshold: float = THRESH_BLOCK,
        borderline_threshold: float = THRESH_BORDERLINE,
    ) -> None:
        self._local = local_guard
        self._remote = remote_guard
        self._block_threshold = block_threshold
        self._borderline_threshold = borderline_threshold

    def _build_verdict(
        self,
        p_mal: float,
        windows: int,
        latency_ms: float,
        source: InjectionSource,
        engine: str,
    ) -> SecurityVerdict:
        blocked = p_mal >= self._block_threshold
        status: Literal["benign", "borderline", "malicious", "skipped_unavailable"]
        if blocked:
            status = "malicious"
        elif p_mal >= self._borderline_threshold:
            status = "borderline"
        else:
            status = "benign"
        return SecurityVerdict(
            malicious_prob=round(p_mal, 4),
            benign_prob=round(max(0.0, 1.0 - p_mal), 4),
            status=status,
            source=source,
            terminate_immediately=blocked,
            deterministic_reply=DETERMINISTIC_INJECTION_RESPONSES[source] if blocked else None,
            windows_scanned=windows,
            latency_ms=latency_ms,
            engine=engine,
        )

    def inspect_input(self, text: str, source: InjectionSource = "direct_text") -> SecurityVerdict:
        with trace_span(
            "security",
            "inspect_input",
            attributes={"source": source, "text_len": len(text or "")},
            inputs={
                "source": source,
                "text_len": len(text or ""),
                "text_preview": (text or "")[:300],
                "block_threshold": self._block_threshold,
                "borderline_threshold": self._borderline_threshold,
            },
        ) as sp:
            if not text.strip():
                sp.set_status("skipped")
                sp.set_attributes(engine="none", status_label="benign")
                sp.set_outputs(engine="none", verdict_status="benign", malicious_prob=0.0, terminate_immediately=False)
                return SecurityVerdict(source=source, engine="none")

            fallback_used = False
            if self._local is not None:
                try:
                    p_mal, windows, latency_ms = self._local.score_text(text)
                    verdict = self._build_verdict(p_mal, windows, latency_ms, source, "local_onnx_prompt_guard_22m")
                    out = {
                        "engine": verdict.engine,
                        "verdict_status": verdict.status,
                        "malicious_prob": verdict.malicious_prob,
                        "benign_prob": verdict.benign_prob,
                        "windows_scanned": windows,
                        "terminate_immediately": verdict.terminate_immediately,
                        "fallback_used": False,
                    }
                    sp.set_attributes(**out)
                    sp.set_outputs(**out)
                    if verdict.terminate_immediately:
                        sp.set_status("blocked")
                    return verdict
                except Exception as exc:
                    fallback_used = True
                    sp.add_event("local_fallback_to_remote", error=f"{type(exc).__name__}: {exc}"[:160])
                    log_event(
                        "security",
                        "local_fallback_to_remote",
                        level=logging.WARNING,
                        source=source,
                        error=f"{type(exc).__name__}: {exc}"[:160],
                    )

            if self._remote is not None:
                try:
                    p_mal, windows, latency_ms = self._remote.score_text(text)
                    verdict = self._build_verdict(p_mal, windows, latency_ms, source, "groq_prompt_guard_22m")
                    out = {
                        "engine": verdict.engine,
                        "verdict_status": verdict.status,
                        "malicious_prob": verdict.malicious_prob,
                        "benign_prob": verdict.benign_prob,
                        "windows_scanned": windows,
                        "terminate_immediately": verdict.terminate_immediately,
                        "fallback_used": True,
                    }
                    sp.set_attributes(**out)
                    sp.set_outputs(**out)
                    sp.set_status("blocked" if verdict.terminate_immediately else ("fallback" if fallback_used else "ok"))
                    return verdict
                except Exception as exc:
                    sp.add_event("remote_guard_failed", error=f"{type(exc).__name__}: {exc}"[:160])
                    log_event(
                        "security",
                        "remote_guard_failed",
                        level=logging.WARNING,
                        source=source,
                        error=f"{type(exc).__name__}: {exc}"[:160],
                    )

            sp.set_status("fallback")
            sp.set_attributes(engine="unavailable", verdict_status="skipped_unavailable", fallback_used=fallback_used)
            sp.set_outputs(engine="unavailable", verdict_status="skipped_unavailable", fallback_used=fallback_used)
            return SecurityVerdict(status="skipped_unavailable", source=source, engine="unavailable")

    def inspect_external_snippets(
        self,
        snippets: list[str],
        source: Literal["indirect_web_search", "indirect_kb_retrieval", "indirect_vision_ocr"],
    ) -> SecurityVerdict:
        clean = [s for s in snippets if s and s.strip()]
        op_name = {
            "indirect_web_search": "inspect_web_snippets",
            "indirect_kb_retrieval": "inspect_kb_snippets",
            "indirect_vision_ocr": "inspect_vision_snippets",
        }.get(source, "inspect_external_snippets")
        with trace_span(
            "security",
            op_name,
            attributes={"source": source, "snippet_count": len(clean)},
            inputs={
                "source": source,
                "snippet_count": len(clean),
                "snippet_previews": [s[:180] for s in clean[:4]],
                "block_threshold": self._block_threshold,
                "borderline_threshold": self._borderline_threshold,
            },
        ) as sp:
            if not clean:
                sp.set_status("skipped")
                sp.set_attributes(engine="none", verdict_status="benign")
                sp.set_outputs(engine="none", verdict_status="benign", malicious_prob=0.0, terminate_immediately=False)
                return SecurityVerdict(source=source, engine="none")

            fallback_used = False
            if self._local is not None:
                try:
                    p_mal, windows, latency_ms = self._local.score_batch(clean)
                    verdict = self._build_verdict(p_mal, windows, latency_ms, source, "local_onnx_prompt_guard_22m")
                    out = {
                        "engine": verdict.engine,
                        "verdict_status": verdict.status,
                        "malicious_prob": verdict.malicious_prob,
                        "benign_prob": verdict.benign_prob,
                        "windows_scanned": windows,
                        "terminate_immediately": verdict.terminate_immediately,
                        "fallback_used": False,
                    }
                    sp.set_attributes(**out)
                    sp.set_outputs(**out)
                    if verdict.terminate_immediately:
                        sp.set_status("blocked")
                    return verdict
                except Exception as exc:
                    fallback_used = True
                    sp.add_event("local_fallback_to_remote", error=f"{type(exc).__name__}: {exc}"[:160])
                    log_event(
                        "security",
                        "local_fallback_to_remote",
                        level=logging.WARNING,
                        source=source,
                        error=f"{type(exc).__name__}: {exc}"[:160],
                    )

            if self._remote is not None:
                try:
                    p_mal, windows, latency_ms = self._remote.score_batch(clean)
                    verdict = self._build_verdict(p_mal, windows, latency_ms, source, "groq_prompt_guard_22m")
                    out = {
                        "engine": verdict.engine,
                        "verdict_status": verdict.status,
                        "malicious_prob": verdict.malicious_prob,
                        "benign_prob": verdict.benign_prob,
                        "windows_scanned": windows,
                        "terminate_immediately": verdict.terminate_immediately,
                        "fallback_used": True,
                    }
                    sp.set_attributes(**out)
                    sp.set_outputs(**out)
                    sp.set_status("blocked" if verdict.terminate_immediately else ("fallback" if fallback_used else "ok"))
                    return verdict
                except Exception as exc:
                    sp.add_event("remote_guard_failed", error=f"{type(exc).__name__}: {exc}"[:160])
                    log_event(
                        "security",
                        "remote_guard_failed",
                        level=logging.WARNING,
                        source=source,
                        error=f"{type(exc).__name__}: {exc}"[:160],
                    )

            sp.set_status("fallback")
            sp.set_attributes(engine="unavailable", verdict_status="skipped_unavailable", fallback_used=fallback_used)
            sp.set_outputs(engine="unavailable", verdict_status="skipped_unavailable", fallback_used=fallback_used)
            return SecurityVerdict(status="skipped_unavailable", source=source, engine="unavailable")
