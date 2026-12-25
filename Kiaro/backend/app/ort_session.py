"""Shared ONNX Runtime session configuration with Render 512 MB low-memory support."""
from __future__ import annotations

import logging
import os

import onnxruntime as ort

from app.telemetry.logging import log_event


def _is_low_mem_mode() -> bool:
    explicit = os.getenv("KAIRO_LOW_MEM_ORT", "").strip().lower()
    if explicit in ("1", "true", "yes"):
        return True
    if explicit in ("0", "false", "no"):
        return False
    return os.getenv("RENDER", "").strip().lower() in ("1", "true", "yes")


def build_ort_session_options(intra_threads: int = 2) -> ort.SessionOptions:
    """Create SessionOptions tuned either for throughput or constrained 512 MB containers."""
    so = ort.SessionOptions()
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    low_mem = _is_low_mem_mode()
    if low_mem:
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        so.intra_op_num_threads = 1
    else:
        so.intra_op_num_threads = intra_threads
    log_event(
        "ort",
        "session_options",
        level=logging.DEBUG,
        low_mem=low_mem,
        intra_threads=so.intra_op_num_threads,
        inter_threads=so.inter_op_num_threads,
        enable_cpu_mem_arena=so.enable_cpu_mem_arena,
    )
    return so
