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


class InferRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=6000)
    input_mode: InputMode = InputMode.TEXT
    policy_mode: PolicyMode = PolicyMode.AUTO
    media_id: str | None = None
    media_ids: list[str] = Field(default_factory=list)
    has_captured_frame: bool = False
    explicit_image_upload: bool = False
    stt: STTTelemetry | None = None
    force_cross_provider_verify: bool = False


class TelemetryTrace(BaseModel):
    trace_id: str
    created_at: str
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
    security: SecurityVerdict
    gates: EmbeddingGateScores
    signals: ControlPlaneSignals
    budget: BudgetEnvelope
    calls: list[CallTelemetry] = Field(default_factory=list)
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
