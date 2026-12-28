export type InputMode = "text" | "voice" | "voice_video";
export type PolicyMode = "auto" | "eco" | "high_assurance";

export interface ConversationMessage {
  role: "user" | "assistant";
  content: string;
  has_images?: boolean;
}

export type ExecutionPlan =
  | "P0_BLOCK"
  | "P1_VOI_CLARIFY"
  | "P2_FAST_SINGLE"
  | "P3_WEB_FAST_SYNTH"
  | "P3_REASON_SINGLE"
  | "P4_SPEC_PARALLEL_VERIFY"
  | "P_VISION_SMALL"
  | "P_VISION_LARGE"
  | "P_STOP_INCOHERENT"
  | "P_STOP_MISSING_CAMERA";

export interface STTTelemetry {
  avg_logprob: number;
  no_speech_prob: number;
  duration_s: number;
  engine: string;
  language?: string;
  escalated?: boolean;
  compression_ratio?: number;
  speech_ratio?: number;
  filtered_segments?: number;
  audio_id?: string;
  audio_r2_key?: string;
  audio_kb?: number;
  audio_content_type?: string;
  audio_storage?: "" | "disk" | "r2";
  audio_url?: string;
}

export interface SecurityVerdict {
  malicious_prob: number;
  benign_prob: number;
  status: "benign" | "borderline" | "malicious" | "skipped_unavailable";
  source: string;
  terminate_immediately: boolean;
  deterministic_reply: string | null;
  windows_scanned: number;
  latency_ms: number;
  engine: string;
}

export interface EmbeddingGateScores {
  p_simple: number;
  p_web: number;
  simple_latency_ms: number;
  web_latency_ms: number;
  simple_passed: boolean;
  web_triggered: boolean;
  safety_veto_reason: string | null;
  gates_loaded: boolean;
}

export interface ControlPlaneSignals {
  high_risk: number;
  irreducible_ambiguity: number;
  needs_calc: number;
  needs_web: number;
  needs_kb: number;
  trap_risk: number;
  complexity_score: number;
  router_entropy: number;
  complexity_choice: string;
  complexity_probs: Record<string, number>;
  is_incoherent: number;
  needs_camera: number;
  text_route: string;
  vision_route: string;
  selected_tools: string[];
  skipped_clef: boolean;
  fallback_used: boolean;
}

export interface BudgetEnvelope {
  plan: ExecutionPlan;
  band: string;
  max_completion_tokens: number;
  reasoning_effort: string;
  sla_ms: number;
  hedge_after_ms: number | null;
  image_profile: string;
  verify_enabled: boolean;
  cross_provider_verify: boolean;
  reason: string;
}

export interface ConfidenceBreakdown {
  calibrated: number;
  raw_heuristic: number;
  threshold: number;
  factors: Record<string, number>;
  logit_z?: number | null;
  bias?: number | null;
  contributions?: Record<string, number>;
  penalties?: Record<string, number>;
}

export interface CallTelemetry {
  provider: string;
  model: string;
  role: string;
  wall_ms: number;
  queue_ms: number;
  completion_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  reasoning_tokens: number;
  equiv_usd: number;
  actual_usd: number;
  ok: boolean;
  finish_reason: string;
  error: string;
  retries_429: number;
}

export interface CostBreakdown {
  llm_usd: number;
  router_usd: number;
  search_usd: number;
  total_equiv_usd: number;
  actual_usd: number;
}

export interface DagNodeState {
  id: string;
  label: string;
  status: "idle" | "running" | "succeeded" | "skipped" | "escalated" | "blocked";
  latency_ms: number;
  detail: string;
}

export interface MediaAssetRef {
  media_id: string;
  sha256: string;
  r2_key: string;
  content_type: string;
  orig_kb: number;
  stored_kb: number;
  width: number;
  height: number;
  storage: "memory" | "disk" | "r2";
  url: string;
}

export interface MediaUploadResponse {
  media_id: string;
  raw_kb: number;
  stored_kb?: number;
  saved_pct?: number;
  content_type?: string;
  width?: number;
  height?: number;
  r2_key?: string;
  storage?: "memory" | "disk" | "r2";
  url?: string;
  deduplicated?: boolean;
  ephemeral?: boolean;
}

export interface TraceSpan {
  span_id: string;
  parent_span_id: string | null;
  trace_id: string;
  request_id: string;
  component: string;
  operation: string;
  started_at: string;
  start_offset_ms: number;
  duration_ms: number;
  status: "ok" | "error" | "skipped" | "blocked" | "cancelled" | "fallback";
  attributes: Record<string, unknown>;
  error?: string | null;
}

export interface TelemetryTrace {
  trace_id: string;
  created_at: string;
  request_id?: string;
  session_id?: string;
  environment?: string;
  run_tag?: string;
  router_model?: string;
  query: string;
  input_mode: InputMode;
  policy_mode: PolicyMode;
  answer: string;
  action_taken: string;
  plan: ExecutionPlan;
  band: string;
  stop_reason: string;
  blocked: boolean;
  abstained: boolean;
  verified: boolean;
  escalated: boolean;
  hedged: boolean;
  cross_family_agree: boolean | null;
  reconcile_note: string;
  wall_ms: number;
  under_sla: boolean;
  sla_ms: number;
  confidence: ConfidenceBreakdown;
  cost: CostBreakdown;
  total_tokens: number;
  reasoning_tokens: number;
  llm_calls: number;
  image_profile: string;
  image_raw_kb: number;
  image_sent_kb: number;
  image_kb_saved: number;
  media_assets?: MediaAssetRef[];
  security: SecurityVerdict;
  gates: EmbeddingGateScores;
  signals: ControlPlaneSignals;
  budget: BudgetEnvelope;
  stt?: STTTelemetry | null;
  calls: CallTelemetry[];
  spans?: TraceSpan[];
  dag_nodes: DagNodeState[];
  citations: Array<{ title: string; kind: string; url?: string; snippet: string }>;
  tool_outputs: Record<string, unknown>;
}

export interface HealthStatus {
  status: string;
  environment?: string;
  log_format?: string;
  log_level?: string;
  run_tag?: string;
  onnx_gates_loaded: boolean;
  providers: Record<string, boolean>;
  ewma_ms: Record<string, { ms: number; queue_ms: number; tps: number }>;
  sla_ms: number;
  telemetry?: {
    traces: number;
    spans: number;
    events: number;
    baselines: number;
  };
  telemetry_backend?: Record<string, unknown>;
  media_backend?: Record<string, unknown>;
}

export interface BaselineResult {
  arch: string;
  answer: string;
  plan: string;
  wall_ms: number;
  under_sla: boolean;
  total_equiv_usd: number;
  total_tokens: number;
  reasoning_tokens: number;
  llm_calls: number;
  verified: boolean;
  escalated: boolean;
  stop_reason: string;
  calls: CallTelemetry[];
  trace?: TelemetryTrace | null;
}

export interface CompareResponse {
  query: string;
  kairo: TelemetryTrace;
  baseline: BaselineResult;
  latency_delta_ms: number;
  latency_saved_pct: number;
  cost_saved_pct: number;
  tokens_delta: number;
}

export interface CompareBaselineEntry {
  baseline: BaselineResult;
  latency_delta_ms: number;
  latency_saved_pct: number;
  cost_saved_pct: number;
  tokens_delta: number;
}

export interface CompareAllResponse {
  query: string;
  kairo: TelemetryTrace;
  baselines: CompareBaselineEntry[];
}

export interface TraceListItem {
  trace_id: string;
  created_at: string;
  query: string;
  plan: string;
  stop_reason: string;
  wall_ms: number;
  under_sla: number;
  blocked: number;
  calibrated_conf: number;
  total_equiv_usd: number;
}
