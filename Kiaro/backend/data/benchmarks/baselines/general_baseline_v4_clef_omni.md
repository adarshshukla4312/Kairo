# KAIRO Baseline: `general_baseline_v4_clef_omni`

- **Baseline ID:** `bl_4bce336fb6`
- **Created:** `2026-12-25T18:35:22Z`
- **Environment:** `local` | **Run Tag:** `general_baseline_v4_clef_omni` | **Router:** `@cf/cloudflare/clef-omni`
- **Counts:** `34` traces · `407` spans · `6` events

## End-to-End Summary

| Metric | Value |
|---|---|
| Under 2000 ms SLA | 85.3% |
| Wall Mean / p50 / p95 / p99 | 1826.0 / 1322.2 / 7901.7 / 14880.3 ms |
| Wall Max | 14880.3 ms |
| Mean / Total Equiv Cost | $0.000362 / $0.012320 |
| Mean / Total Tokens | 437.5 / 14874 |
| Confidence Mean / p50 / Below Thresh | 0.888 / 0.891 / 2.9% |
| Accuracy (labeled suite) | **100.0%** |

## Routing & Operational Rates

| Rate | % |
|---|---|
| `blocked_pct` | 14.71% |
| `abstained_pct` | 14.71% |
| `verified_pct` | 11.76% |
| `escalated_pct` | 2.94% |
| `hedged_pct` | 11.76% |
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
| `budget.solve_budget` | 29 | 0.0 | 0.0 | 0.1 | 0.1 | 0 | 0 | 0 |
| `confidence.confidence_gate` | 50 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| `orchestrator.stage0_screen` | 34 | 15.6 | 14.7 | 24.6 | 31.3 | 0 | 0 | 0 |
| `orchestrator.stage1_control_plane` | 29 | 792.6 | 571.9 | 1339.3 | 7318.7 | 0 | 0 | 4 |
| `orchestrator.stage3_execute_plan` | 29 | 1323.9 | 738.2 | 2027.4 | 14325.3 | 0 | 0 | 0 |
| `orchestrator.stage4_confidence_stop` | 29 | 0.9 | 0.9 | 1.8 | 1.8 | 0 | 0 | 0 |
| `provider.clef.decision_route` | 25 | 810.9 | 519.8 | 783.8 | 7230.1 | 0 | 0 | 0 |
| `provider.groq.chat.adjudicator` | 1 | 13475.0 | 13475.0 | 13475.0 | 13475.0 | 0 | 0 | 0 |
| `provider.groq.chat.primary` | 25 | 697.0 | 642.5 | 1004.6 | 1092.1 | 0 | 0 | 0 |
| `provider.groq.chat.primary_hedge` | 4 | 928.2 | 749.7 | 1333.8 | 1333.8 | 0 | 0 | 0 |
| `provider.groq.chat.verifier` | 1 | 644.4 | 644.4 | 644.4 | 644.4 | 0 | 0 | 0 |
| `provider.tavily.web_search` | 2 | 1195.9 | 1157.9 | 1233.9 | 1233.9 | 0 | 0 | 0 |
| `rag.retrieve` | 21 | 6.9 | 6.5 | 11.1 | 11.3 | 0 | 0 | 0 |
| `reconciler.reconcile_cross_family` | 4 | 0.1 | 0.1 | 0.1 | 0.1 | 0 | 0 | 0 |
| `routing.gates.evaluate` | 34 | 9.8 | 9.3 | 16.0 | 18.6 | 0 | 0 | 0 |
| `security.inspect_external_snippets` | 22 | 59.8 | 62.9 | 83.4 | 106.7 | 0 | 0 | 0 |
| `security.inspect_input` | 34 | 14.3 | 13.4 | 23.6 | 30.2 | 0 | 0 | 0 |
| `tools.speculative_prefetch` | 34 | 0.1 | 0.1 | 0.3 | 0.3 | 0 | 0 | 0 |

## Per-Model Call Telemetry

| Provider:Model | Calls | OK Rate | Mean ms | p95 ms | Queue ms | Tokens | 429s | Equiv USD |
|---|---|---|---|---|---|---|---|---|
| `cloudflare:@cf/cloudflare/clef-omni` | 25 | 100.0% | 810.7 | 783.5 | 0.0 | 0 | 0 | $0.001250 |
| `groq:openai/gpt-oss-120b` | 12 | 100.0% | 846.5 | 1091.9 | 246.0 | 7152 | 0 | $0.002054 |
| `groq:openai/gpt-oss-20b` | 4 | 100.0% | 928.0 | 1333.7 | 404.9 | 1899 | 0 | $0.000267 |
| `groq:qwen/qwen3.8-27b` | 15 | 100.0% | 597.9 | 1061.0 | 67.0 | 5823 | 2 | $0.000749 |
| `tavily:tavily-fast` | 2 | 100.0% | 1195.8 | 1233.8 | 0.0 | 0 | 0 | $0.008000 |

## Local Component Metrics

### `simple_gate`
```json
{
  "eval_simple_120": {
    "p50_ms": 3.4,
    "p95_ms": 4.8,
    "mean_ms": 3.55,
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
    "p50_ms": 4.3,
    "p95_ms": 8.8,
    "mean_ms": 4.98,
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
    "p50_ms": 3.1,
    "p95_ms": 4.2,
    "mean_ms": 3.16,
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
    "p50_ms": 3.8,
    "p95_ms": 7.9,
    "mean_ms": 4.46,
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
  "p50_ms": 5.9,
  "p95_ms": 6.6,
  "mean_ms": 6.01
}
```
### `local_rag`
```json
{
  "n_docs": 14,
  "positive_recall_pct": 100.0,
  "negative_precision_pct": 66.67,
  "p50_ms": 3.92,
  "p95_ms": 4.99
}
```
### `local_tools`
```json
{
  "accuracy_pct": 100.0,
  "p50_ms": 0.07,
  "p95_ms": 0.69
}
```
### `stt_local_dsp`
```json
{
  "silence_gate_rejected": true,
  "silence_gate_ms": 1.78
}
```
### `media_compression`
```json
{
  "small_vision_fast": {
    "ms": 20.54,
    "raw_kb": 8,
    "sent_kb": 1,
    "dims": "512x384"
  },
  "small_vision_text": {
    "ms": 24.23,
    "raw_kb": 8,
    "sent_kb": 3,
    "dims": "768x576"
  },
  "large_vision_hq": {
    "ms": 27.72,
    "raw_kb": 8,
    "sent_kb": 5,
    "dims": "1024x768"
  }
}
```

## Component Event Latencies

| Event (`component.operation`) | N | Mean ms | p50 ms | p95 ms | Err | Fb | Skip |
|---|---|---|---|---|---|---|---|
| `media.baseline_eval` | 1 | 91.2 | 91.2 | 91.2 | 0 | 0 | 0 |
| `rag.baseline_eval` | 1 | 39.1 | 39.1 | 39.1 | 0 | 0 | 0 |
| `routing.gates.baseline_eval` | 1 | 1206.4 | 1206.4 | 1206.4 | 0 | 0 | 0 |
| `security.baseline_eval` | 1 | 60.1 | 60.1 | 60.1 | 0 | 0 | 0 |
| `stt.baseline_eval` | 1 | 2.0 | 2.0 | 2.0 | 0 | 0 | 0 |
| `tools.baseline_eval` | 1 | 1.0 | 1.0 | 1.0 | 0 | 0 | 0 |
