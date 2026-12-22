# KAIRO Domain Glossary

Use these exact terms across code, tests, telemetry, and UI.

## Core Domain Types

- **`InputMode`**: Entry modality of a turn (`text`, `voice`, `voice_video`).
- **`PolicyMode`**: User-selected assurance/cost posture (`auto`, `eco`, `high_assurance`).
- **`ExecutionPlan`**: The budget-allocated execution lane selected for a turn:
  - `P0_BLOCK`: Hard air-gap security termination (0 Clef, 0 LLM, 0 tools).
  - `P1_VOI_CLARIFY`: Ambiguity-Before-Tools early stop (`A_irr >= 0.58`, `!acute_hazard`); discards speculative web search and asks concise clarifying questions.
  - `P2_FAST_SINGLE`: Fast-path single call (`qwen/qwen3.8-27b`, `reasoning_effort="none"`, tail-hedged at `680 ms`).
  - `P3_WEB_FAST_SYNTH`: Speculative `Tavily-fast` joined with `qwen/qwen3.8-27b (none)`.
  - `P3_REASON_SINGLE`: Multi-step / math / tool reasoning on `openai/gpt-oss-120b` (`reasoning_effort="low"`, `max_completion_tokens >= 640`, tail-hedged at `1100 ms`).
  - `P4_SPEC_PARALLEL_VERIFY`: Zero-sycophancy parallel cross-family race (`gpt-oss-120b` || `qwen/qwen3.8-27b` or `deepseek/deepseek-v4.1-flash-1017`), reconciled in `< 2 ms`.
  - `P_VISION_SMALL` / `P_VISION_LARGE`: Visual perception (`qwen/qwen3.8-27b` `512-768px`) or high-assurance multimodal (`deepseek/deepseek-v4-flash-vision-exp` `1024px`).
- **`SecurityVerdict`**: Output of `PromptGuard` (`benign`, `borderline`, `malicious`, `skipped_unavailable`) with `malicious_prob`, `source` (`direct_text`, `direct_voice`, `direct_voice_video`, `indirect_web_search`, `indirect_kb_retrieval`, `indirect_vision_ocr`), and `terminate_immediately` (`p_malicious >= 0.85`).
- **`EmbeddingGateScores`**: Outputs from the two local `BAAI/bge-small-en-v1.5` INT8 ONNX Cosine-Prototype gates (`p_simple`, `p_web`, latencies, and `safety_veto_reason`).
- **`ControlPlaneSignals`**: The 7 core routing signals from `@cf/cloudflare/clef-omni` (`high_risk`, `irreducible_ambiguity`, `needs_calc`, `needs_web`, `needs_kb`, `trap_risk`, `complexity_score`, `router_entropy`) plus multimodal signals (`is_incoherent`, `needs_camera`, `text_route`, `vision_route`, `selected_tools`).
- **`BudgetEnvelope`**: Allocated `ExecutionPlan`, `max_completion_tokens`, `reasoning_effort`, `sla_ms` (`2000.0`), `hedge_after_ms`, `image_profile`, and `verify_enabled`.
- **`ClaimReconciliation`**: Result of the `< 2 ms` deterministic cross-family reconciliation kernel comparing Stream A's answer against Stream B's canonical JSON audit (`agreed`, `score`, `note`, `stance_a`, `stance_b`).
- **`CalibrationVector`**: The 14 observable execution features fed into the 5-fold CV logistic calibrator (`bias = +2.0905`) to yield calibrated confidence `C_t` and factor contributions.
- **`StopReason`**: Explicit optimal-stopping outcome (`zero_voi_security_block`, `voi_early_stop_clarify`, `fast_path_sufficient`, `web_grounded_fast_synth`, `reason_single_sufficient`, `parallel_cross_family_consensus`, `adjudicated_divergence`, `auto_escalated_truncation_or_tool_mismatch`, `sla_deadline_best_available`, `abstain_safe`, `stop_incoherent`, `stop_missing_camera`).
- **`TelemetryTrace`**: Complete persisted execution record (`trace_id`, `plan`, `stop_reason`, `wall_ms`, `under_sla`, `actual_usd`, `equiv_usd`, `cost_breakdown`, `confidence`, `tokens`, `image_bytes_saved`, `calls`, `dag_nodes`, `signals`).
- **`CompareResult`**: Side-by-side proof comparing `KAIRO Adaptive` against a fixed baseline (`FIXED_SMALL`, `FIXED_LARGE_SERIAL`, `OLD_SERIAL_KAIRO`) with latency, cost, and token deltas.

## Architecture Vocabulary

- **Module**: A cohesive unit with a single small **Interface** and a deep **Implementation**.
- **Seam**: The public boundary where behavior is tested and adapters can be swapped without editing callers.
- **Adapter**: A concrete implementation satisfying an interface at a seam (e.g., `ProviderHub` vs. `FakeProviderHub`, `CompositePromptGuard` vs. `FakePromptGuard`).
