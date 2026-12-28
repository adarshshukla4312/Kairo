"""Typed contracts and seams for KAIRO-SPEC v4."""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class InputMode(str, Enum):
    TEXT = "text"
    VOICE = "voice"
    VOICE_VIDEO = "voice_video"


class PolicyMode(str, Enum):
    AUTO = "auto"
    ECO = "eco"
    HIGH_ASSURANCE = "high_assurance"


class ExecutionPlan(str, Enum):
    P0_BLOCK = "P0_BLOCK"
    P1_VOI_CLARIFY = "P1_VOI_CLARIFY"
    P2_FAST_SINGLE = "P2_FAST_SINGLE"
    P3_WEB_FAST_SYNTH = "P3_WEB_FAST_SYNTH"
    P3_REASON_SINGLE = "P3_REASON_SINGLE"
    P4_SPEC_PARALLEL_VERIFY = "P4_SPEC_PARALLEL_VERIFY"
    P_VISION_SMALL = "P_VISION_SMALL"
    P_VISION_LARGE = "P_VISION_LARGE"
    P_STOP_INCOHERENT = "P_STOP_INCOHERENT"
    P_STOP_MISSING_CAMERA = "P_STOP_MISSING_CAMERA"


class ToolName(str, Enum):
    CALCULATOR = "safe_calculator"
    UNIT_CONVERTER = "unit_converter"
    KB_RETRIEVAL = "knowledge_lookup"
    DATETIME = "get_current_datetime"
    WEB_SEARCH = "web_search"


InjectionSource = Literal[
    "direct_text",
    "direct_voice",
    "direct_voice_video",
    "indirect_web_search",
    "indirect_kb_retrieval",
    "indirect_vision_ocr",
]

ImageProfile = Literal["none", "small_vision_fast", "small_vision_text", "large_vision_hq"]

SpanStatus = Literal["ok", "error", "skipped", "blocked", "cancelled", "fallback"]


class MediaAssetRef(BaseModel):
    media_id: str
    sha256: str = ""
    r2_key: str = ""
    content_type: str = "image/webp"
    orig_kb: int = 0
    stored_kb: int = 0
    width: int = 0
    height: int = 0
    storage: Literal["memory", "disk", "r2"] = "memory"
    url: str = ""


class TraceSpan(BaseModel):
    span_id: str
    parent_span_id: str | None = None
    trace_id: str = ""
    request_id: str = ""
    component: str
    operation: str
    started_at: str
    ended_at: str = ""
    start_offset_ms: float = 0.0
    duration_ms: float = 0.0
    status: SpanStatus = "ok"
    attributes: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, Any] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)
    events: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None


class ComponentEvent(BaseModel):
    event_id: str
    created_at: str
    request_id: str = ""
    trace_id: str = ""
    session_id: str = ""
    environment: str = "local"
    run_tag: str = ""
    component: str
    operation: str
    status: SpanStatus = "ok"
    duration_ms: float = 0.0
    attributes: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class LatencyPercentiles(BaseModel):
    n: int = 0
    mean_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    max_ms: float = 0.0
    error_count: int = 0
    fallback_count: int = 0
    skipped_count: int = 0


class SignalDistribution(BaseModel):
    n: int = 0
    mean: float = 0.0
    p50: float = 0.0
    p95: float = 0.0
    above_half_rate: float = 0.0


class BaselineSnapshot(BaseModel):
    baseline_id: str
    name: str
    created_at: str
    environment: str
    run_tag: str = ""
    router_model: str = ""
    source: str = "trace_store"
    filters: dict[str, Any] = Field(default_factory=dict)
    n_traces: int = 0
    n_spans: int = 0
    n_events: int = 0
    sla_ms: float = 2000.0
    under_sla_pct: float = 0.0
    wall_ms: LatencyPercentiles = Field(default_factory=LatencyPercentiles)
    rates: dict[str, float] = Field(default_factory=dict)
    cost: dict[str, float] = Field(default_factory=dict)
    tokens: dict[str, float] = Field(default_factory=dict)
    plan_distribution: dict[str, int] = Field(default_factory=dict)
    band_distribution: dict[str, int] = Field(default_factory=dict)
    stop_reason_distribution: dict[str, int] = Field(default_factory=dict)
    input_mode_distribution: dict[str, int] = Field(default_factory=dict)
    confidence: dict[str, float] = Field(default_factory=dict)
    decision_signals: dict[str, SignalDistribution] = Field(default_factory=dict)
    complexity_choice_distribution: dict[str, int] = Field(default_factory=dict)
    stage_latencies: dict[str, LatencyPercentiles] = Field(default_factory=dict)
    component_event_latencies: dict[str, LatencyPercentiles] = Field(default_factory=dict)
    model_stats: dict[str, dict[str, Any]] = Field(default_factory=dict)
    local_component_metrics: dict[str, Any] = Field(default_factory=dict)
    quality_metrics: dict[str, Any] = Field(default_factory=dict)


class BaselineDiff(BaseModel):
    base_id: str
    base_name: str
    candidate_id: str
    candidate_name: str
    created_at: str
    summary_deltas: dict[str, float] = Field(default_factory=dict)
    stage_latency_deltas_ms: dict[str, dict[str, float]] = Field(default_factory=dict)
    plan_shift_pct: dict[str, float] = Field(default_factory=dict)
    signal_mean_deltas: dict[str, float] = Field(default_factory=dict)
    quality_deltas: dict[str, float] = Field(default_factory=dict)
    regressions: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    passed: bool = True


class STTTelemetry(BaseModel):
    avg_logprob: float = -0.15
    no_speech_prob: float = 0.02
    duration_s: float = 0.0
    engine: str = "groq_whisper_turbo"
    language: str = "en"
    escalated: bool = False
    compression_ratio: float = 1.0
    speech_ratio: float = 1.0
    filtered_segments: int = 0
    audio_id: str = ""
    audio_r2_key: str = ""
    audio_kb: int = 0
    audio_content_type: str = ""
    audio_storage: Literal["", "disk", "r2"] = ""
    audio_url: str = ""


class SecurityVerdict(BaseModel):
    malicious_prob: float = 0.0
    benign_prob: float = 1.0
    status: Literal["benign", "borderline", "malicious", "skipped_unavailable"] = "benign"
    source: InjectionSource = "direct_text"
    terminate_immediately: bool = False
    deterministic_reply: str | None = None
    windows_scanned: int = 0
    latency_ms: float = 0.0
    engine: str = "none"


class EmbeddingGateScores(BaseModel):
    p_simple: float = 0.0
    p_web: float = 0.0
    simple_latency_ms: float = 0.0
    web_latency_ms: float = 0.0
    simple_passed: bool = False
    web_triggered: bool = False
    safety_veto_reason: str | None = None
    gates_loaded: bool = False


class ControlPlaneSignals(BaseModel):
    high_risk: float = 0.0
    irreducible_ambiguity: float = 0.0
    needs_calc: float = 0.0
    needs_web: float = 0.0
    needs_kb: float = 0.0
    trap_risk: float = 0.0
    complexity_score: float = 0.5
    router_entropy: float = 0.5
    complexity_choice: str = "medium"
    complexity_probs: dict[str, float] = Field(default_factory=dict)
    is_incoherent: float = 0.0
    needs_camera: float = 0.0
    text_route: str = "small_llm"
    vision_route: str = "small_vision"
    selected_tools: list[ToolName] = Field(default_factory=list)
    skipped_clef: bool = False
    fallback_used: bool = False


class BudgetEnvelope(BaseModel):
    plan: ExecutionPlan
    band: Literal["B0_ZERO", "B1_MICRO", "B2_FAST", "B3_BALANCED", "B4_CRITICAL"]
    max_completion_tokens: int = 220
    reasoning_effort: Literal["none", "low", "medium"] = "none"
    sla_ms: float = 2000.0
    hedge_after_ms: float | None = None
    image_profile: ImageProfile = "none"
    verify_enabled: bool = False
    cross_provider_verify: bool = False
    reason: str = ""


class ClaimReconciliation(BaseModel):
    agreed: bool
    score: float
    note: str
    stance_a: str = "ANSWER"
    stance_b: str = "ANSWER"


class ConfidenceBreakdown(BaseModel):
    calibrated: float
    raw_heuristic: float
    threshold: float
    factors: dict[str, float] = Field(default_factory=dict)
    logit_z: float | None = None
    bias: float | None = None
    contributions: dict[str, float] = Field(default_factory=dict)
    penalties: dict[str, float] = Field(default_factory=dict)


class CallTelemetry(BaseModel):
    provider: str
    model: str
    role: str
    wall_ms: float
    total_attempt_wall_ms: float = 0.0
    queue_ms: float = 0.0
    completion_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    equiv_usd: float = 0.0
    actual_usd: float = 0.0
    ok: bool = True
    finish_reason: str = "stop"
    error: str = ""
    retries_429: int = 0
    span_id: str = ""
    temperature: float | None = None
    max_tokens: int | None = None
    reasoning_effort: str | None = None


class CostBreakdown(BaseModel):
    llm_usd: float = 0.0
    router_usd: float = 0.0
    search_usd: float = 0.0
    total_equiv_usd: float = 0.0
    actual_usd: float = 0.0


class DagNodeState(BaseModel):
    id: str
    label: str
    status: Literal["idle", "running", "succeeded", "skipped", "escalated", "blocked"]
    latency_ms: float = 0.0
    detail: str = ""


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=2000)
    has_images: bool = False


class InferRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=6000)
    input_mode: InputMode = InputMode.TEXT
    policy_mode: PolicyMode = PolicyMode.AUTO
    media_id: str | None = None
    media_ids: list[str] = Field(default_factory=list)
    recent_media_ids: list[str] = Field(default_factory=list, max_length=3)
    history: list[ConversationMessage] = Field(default_factory=list, max_length=12)
    has_captured_frame: bool = False
    explicit_image_upload: bool = False
    stt: STTTelemetry | None = None
    force_cross_provider_verify: bool = False


class TelemetryTrace(BaseModel):
    trace_id: str
    created_at: str
    request_id: str = ""
    session_id: str = ""
    environment: str = "local"
    run_tag: str = ""
    router_model: str = ""
    query: str
    input_mode: InputMode
    policy_mode: PolicyMode
    answer: str
    action_taken: str
    plan: ExecutionPlan
    band: str
    stop_reason: str
    blocked: bool = False
    abstained: bool = False
    verified: bool = False
    escalated: bool = False
    hedged: bool = False
    cross_family_agree: bool | None = None
    reconcile_note: str = ""
    wall_ms: float
    under_sla: bool
    sla_ms: float = 2000.0
    confidence: ConfidenceBreakdown
    cost: CostBreakdown
    total_tokens: int = 0
    reasoning_tokens: int = 0
    llm_calls: int = 0
    image_profile: ImageProfile = "none"
    image_raw_kb: int = 0
    image_sent_kb: int = 0
    image_kb_saved: int = 0
    media_assets: list[MediaAssetRef] = Field(default_factory=list)
    security: SecurityVerdict
    gates: EmbeddingGateScores
    signals: ControlPlaneSignals
    budget: BudgetEnvelope
    stt: STTTelemetry | None = None
    calls: list[CallTelemetry] = Field(default_factory=list)
    spans: list[TraceSpan] = Field(default_factory=list)
    dag_nodes: list[DagNodeState] = Field(default_factory=list)
    citations: list[dict[str, str]] = Field(default_factory=list)
    tool_outputs: dict[str, Any] = Field(default_factory=dict)


class CompareRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=6000)
    baseline: Literal["FIXED_SMALL", "FIXED_LARGE_DIRECT", "FIXED_LARGE_SERIAL", "OLD_SERIAL_KAIRO"] = "FIXED_LARGE_DIRECT"
    policy_mode: PolicyMode = PolicyMode.AUTO


class BaselineResult(BaseModel):
    arch: str
    answer: str
    plan: str
    wall_ms: float
    under_sla: bool
    total_equiv_usd: float
    total_tokens: int
    reasoning_tokens: int
    llm_calls: int
    verified: bool
    escalated: bool
    stop_reason: str
    calls: list[CallTelemetry] = Field(default_factory=list)
    trace: TelemetryTrace | None = None


class CompareResponse(BaseModel):
    query: str
    kairo: TelemetryTrace
    baseline: BaselineResult
    latency_delta_ms: float
    latency_saved_pct: float
    cost_saved_pct: float
    tokens_delta: int


class CompareAllRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=6000)
    policy_mode: PolicyMode = PolicyMode.AUTO


class CompareBaselineEntry(BaseModel):
    baseline: BaselineResult
    latency_delta_ms: float
    latency_saved_pct: float
    cost_saved_pct: float
    tokens_delta: int


class CompareAllResponse(BaseModel):
    query: str
    kairo: TelemetryTrace
    baselines: list[CompareBaselineEntry]
