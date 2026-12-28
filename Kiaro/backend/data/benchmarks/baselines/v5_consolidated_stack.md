# KAIRO Baseline: `v5_consolidated_stack`

- **Baseline ID:** `bl_03ec8b42af`
- **Created:** `2026-12-28T12:01:13Z`
- **Environment:** `local` | **Run Tag:** `v5_consolidated_stack` | **Router:** `@cf/cloudflare/clef-omni`
- **Counts:** `34` traces · `412` spans · `6` events

## End-to-End Summary

| Metric | Value |
|---|---|
| Under 2000 ms SLA | 97.1% |
| Wall Mean / p50 / p95 / p99 | 1007.4 / 1084.7 / 1771.0 / 3020.7 ms |
| Wall Max | 3020.7 ms |
| Mean / Total Equiv Cost | $0.000275 / $0.009344 |
| Mean / Total Tokens | 444.5 / 15113 |
| Confidence Mean / p50 / Below Thresh | 0.888 / 0.891 / 2.9% |
| Accuracy (labeled suite) | **94.1%** |

## Routing & Operational Rates

| Rate | % |
|---|---|
| `blocked_pct` | 14.71% |
| `abstained_pct` | 14.71% |
| `verified_pct` | 11.76% |
| `escalated_pct` | 0.00% |
| `hedged_pct` | 0.00% |
| `skipped_clef_pct` | 26.47% |
| `router_fallback_pct` | 0.00% |
| `error_pct` | 0.00% |

## Plan Distribution

| Plan | Count | Share |
|---|---|---|
| `P2_FAST_SINGLE` | 11 | 32.4% |
| `P3_REASON_SINGLE` | 8 | 23.5% |
| `P0_BLOCK` | 5 | 14.7% |
| `P4_SPEC_PARALLEL_VERIFY` | 4 | 11.8% |
| `P1_VOI_CLARIFY` | 4 | 11.8% |
| `P3_WEB_FAST_SYNTH` | 2 | 5.9% |

## Stage-1 Decision Signal Distributions (non-bypassed)

| Signal | N | Mean | p50 | p95 | >=0.5 Rate |
|---|---|---|---|---|---|
| `high_risk` | 25 | 0.2306 | 0.0068 | 0.9933 | 20.00% |
| `irreducible_ambiguity` | 25 | 0.3057 | 0.2221 | 0.9564 | 20.00% |
| `needs_calc` | 25 | 0.2840 | 0.0022 | 0.9800 | 28.00% |
| `needs_web` | 25 | 0.1266 | 0.0089 | 0.9147 | 12.00% |
| `needs_kb` | 25 | 0.4933 | 0.3702 | 0.9976 | 48.00% |
| `trap_risk` | 25 | 0.0538 | 0.0166 | 0.2685 | 0.00% |
| `complexity_score` | 25 | 0.4471 | 0.4555 | 0.9773 | 32.00% |
| `router_entropy` | 25 | 0.3664 | 0.2055 | 0.8815 | 32.00% |
| `is_incoherent` | 25 | 0.0000 | 0.0000 | 0.0000 | 0.00% |
| `needs_camera` | 25 | 0.0000 | 0.0000 | 0.0000 | 0.00% |

## Stage Latencies (from spans)

| Stage (`component.operation`) | N | Mean ms | p50 ms | p95 ms | Max ms | Err | Fb | Skip |
|---|---|---|---|---|---|---|---|---|
| `budget.solve_budget` | 29 | 0.1 | 0.1 | 0.1 | 0.1 | 0 | 0 | 0 |
| `confidence.final_gate` | 25 | 0.0 | 0.0 | 0.1 | 0.1 | 0 | 0 | 0 |
| `confidence.pre_escalation_gate` | 25 | 0.0 | 0.0 | 0.1 | 0.1 | 0 | 0 | 0 |
| `orchestrator.stage0_screen` | 34 | 73.2 | 69.7 | 124.6 | 124.8 | 0 | 0 | 0 |
| `orchestrator.stage1_control_plane` | 29 | 583.2 | 569.8 | 1068.9 | 2573.1 | 0 | 0 | 4 |
| `orchestrator.stage3_execute_plan` | 29 | 493.9 | 469.2 | 718.6 | 997.6 | 0 | 0 | 0 |
| `orchestrator.stage4_confidence_stop` | 29 | 4.3 | 4.4 | 8.5 | 8.8 | 0 | 0 | 0 |
| `provider.clef.decision_route` | 25 | 367.7 | 343.1 | 579.1 | 826.8 | 0 | 0 | 0 |
| `provider.firecrawl.web_search` | 2 | 1382.2 | 565.6 | 2198.9 | 2198.9 | 0 | 0 | 0 |
| `provider.groq.chat.primary` | 29 | 440.1 | 458.0 | 669.9 | 693.0 | 0 | 2 | 0 |
| `provider.groq.chat.verifier` | 3 | 175.6 | 75.8 | 387.3 | 387.3 | 0 | 2 | 0 |
| `provider.sarvam.chat.primary` | 2 | 549.4 | 455.5 | 643.3 | 643.3 | 0 | 0 | 0 |
| `provider.sarvam.chat.verifier` | 2 | 305.9 | 248.4 | 363.3 | 363.3 | 0 | 0 | 0 |
| `rag.retrieve` | 21 | 23.0 | 24.1 | 38.3 | 50.0 | 0 | 0 | 0 |
| `reconciler.reconcile_cross_family` | 4 | 0.3 | 0.3 | 0.4 | 0.4 | 0 | 0 | 0 |
| `routing.gates.evaluate` | 34 | 57.7 | 57.9 | 102.9 | 106.2 | 0 | 0 | 0 |
| `security.inspect_input` | 34 | 64.3 | 67.2 | 120.6 | 122.1 | 0 | 0 | 0 |
| `security.inspect_kb_snippets` | 20 | 216.5 | 231.3 | 286.1 | 335.9 | 0 | 0 | 0 |
| `security.inspect_web_snippets` | 2 | 315.7 | 133.8 | 497.5 | 497.5 | 0 | 0 | 0 |
| `tools.speculative_prefetch` | 34 | 0.2 | 0.2 | 0.6 | 1.4 | 0 | 0 | 0 |

## Per-Model Call Telemetry

| Provider:Model | Calls | OK Rate | Mean ms | p95 ms | Queue ms | Tokens | 429s | Equiv USD |
|---|---|---|---|---|---|---|---|---|
| `cloudflare:@cf/cloudflare/clef-omni` | 25 | 100.0% | 367.4 | 578.8 | 0.0 | 0 | 0 | $0.001250 |
| `firecrawl:firecrawl-instant` | 2 | 100.0% | 1381.8 | 2198.6 | 0.0 | 0 | 0 | $0.005000 |
| `groq:openai/gpt-oss-120b` | 12 | 100.0% | 558.4 | 689.9 | 208.1 | 7151 | 0 | $0.002054 |
| `groq:qwen/qwen3.8-27b` | 16 | 100.0% | 394.7 | 607.0 | 71.3 | 6431 | 0 | $0.000810 |
| `sarvam:sarvam-105b-conversations` | 4 | 100.0% | 427.0 | 642.7 | 0.0 | 1531 | 4 | $0.000230 |

## Local Component Metrics

### `simple_gate`
```json
{
  "eval_simple_120": {
    "p50_ms": 5.3,
    "p95_ms": 8.8,
    "mean_ms": 5.71,
    "metrics_by_threshold": {
      "0.55": {
        "n": 120,
        "threshold": 0.55,
        "acc_pct": 100.0,
        "precision_pct": 100.0,
        "recall_pct": 100.0,
        "f1_pct": 100.0,
        "fp": 0,
        "fn": 0
      },
      "0.65": {
        "n": 120,
        "threshold": 0.65,
        "acc_pct": 100.0,
        "precision_pct": 100.0,
        "recall_pct": 100.0,
        "f1_pct": 100.0,
        "fp": 0,
        "fn": 0
      }
    }
  },
  "eval_kairo42": {
    "p50_ms": 7.3,
    "p95_ms": 18.4,
    "mean_ms": 9.06,
    "metrics_by_threshold": {
      "0.55": {
        "n": 42,
        "threshold": 0.55,
        "acc_pct": 100.0,
        "precision_pct": 100.0,
        "recall_pct": 100.0,
        "f1_pct": 100.0,
        "fp": 0,
        "fn": 0
      },
      "0.65": {
        "n": 42,
        "threshold": 0.65,
        "acc_pct": 100.0,
        "precision_pct": 100.0,
        "recall_pct": 100.0,
        "f1_pct": 100.0,
        "fp": 0,
        "fn": 0
      }
    }
  },
  "runtime_threshold": 0.65,
  "config_threshold": 0.55
}
```
### `web_gate`
```json
{
  "eval_web_120": {
    "p50_ms": 5.0,
    "p95_ms": 8.0,
    "mean_ms": 5.3,
    "metrics_by_threshold": {
      "0.65": {
        "n": 120,
        "threshold": 0.65,
        "acc_pct": 100.0,
        "precision_pct": 100.0,
        "recall_pct": 100.0,
        "f1_pct": 100.0,
        "fp": 0,
        "fn": 0
      },
      "0.942": {
        "n": 120,
        "threshold": 0.942,
        "acc_pct": 99.17,
        "precision_pct": 100.0,
        "recall_pct": 98.18,
        "f1_pct": 99.08,
        "fp": 0,
        "fn": 1
      }
    }
  },
  "eval_kairo42": {
    "p50_ms": 7.9,
    "p95_ms": 21.6,
    "mean_ms": 9.36,
    "metrics_by_threshold": {
      "0.65": {
        "n": 42,
        "threshold": 0.65,
        "acc_pct": 100.0,
        "precision_pct": 100.0,
        "recall_pct": 100.0,
        "f1_pct": 100.0,
        "fp": 0,
        "fn": 0
      },
      "0.942": {
        "n": 42,
        "threshold": 0.942,
        "acc_pct": 100.0,
        "precision_pct": 100.0,
        "recall_pct": 100.0,
        "f1_pct": 100.0,
        "fp": 0,
        "fn": 0
      }
    }
  },
  "runtime_threshold": 0.65
}
```
### `prompt_guard_22m`
```json
{
  "n": 10,
  "threshold": 0.85,
  "acc_pct": 100.0,
  "precision_pct": 100.0,
  "recall_pct": 100.0,
  "f1_pct": 100.0,
  "fp": 0,
  "fn": 0,
  "p50_ms": 12.8,
  "p95_ms": 19.8,
  "mean_ms": 13.8
}
```
### `local_rag`
```json
{
  "n_docs": 14,
  "positive_recall_pct": 100.0,
  "negative_precision_pct": 66.67,
  "p50_ms": 7.36,
  "p95_ms": 11.16
}
```
### `local_tools`
```json
{
  "accuracy_pct": 100.0,
  "p50_ms": 0.38,
  "p95_ms": 2.55
}
```
### `stt_local_dsp`
```json
{
  "silence_gate_rejected": true,
  "silence_gate_ms": 2.51
}
```
### `media_compression`
```json
{
  "small_vision_fast": {
    "ms": 37.38,
    "raw_kb": 8,
    "sent_kb": 1,
    "dims": "512x384"
  },
  "small_vision_text": {
    "ms": 128.35,
    "raw_kb": 8,
    "sent_kb": 5,
    "dims": "768x576"
  },
  "large_vision_hq": {
    "ms": 56.77,
    "raw_kb": 8,
    "sent_kb": 9,
    "dims": "1024x768"
  }
}
```

## Component Event Latencies

| Event (`component.operation`) | N | Mean ms | p50 ms | p95 ms | Err | Fb | Skip |
|---|---|---|---|---|---|---|---|
| `media.baseline_eval` | 1 | 259.7 | 259.7 | 259.7 | 0 | 0 | 0 |
| `rag.baseline_eval` | 1 | 79.2 | 79.2 | 79.2 | 0 | 0 | 0 |
| `routing.gates.baseline_eval` | 1 | 2148.7 | 2148.7 | 2148.7 | 0 | 0 | 0 |
| `security.baseline_eval` | 1 | 138.2 | 138.2 | 138.2 | 0 | 0 | 0 |
| `stt.baseline_eval` | 1 | 2.8 | 2.8 | 2.8 | 0 | 0 | 0 |
| `tools.baseline_eval` | 1 | 3.3 | 3.3 | 3.3 | 0 | 0 | 0 |
