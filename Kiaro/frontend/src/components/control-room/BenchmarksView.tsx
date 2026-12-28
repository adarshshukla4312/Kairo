import { useEffect, useState, type KeyboardEvent } from "react";
import { ArrowUp, CaretDown, Play } from "@phosphor-icons/react";
import { fetchBenchmarksReport, runMiniBenchmark } from "../../api/client";
import { getPlanLabel } from "../../lib/dagMapper";
import { humanizeModelName } from "../../lib/modelLabels";
import { MarkdownMessage } from "../ui/MarkdownMessage";
import type { ExecutionPlan } from "../../types/kairo";

type BenchmarkTab = "pipeline" | "gates";

interface PipelineSummaryRow {
  n: number;
  accuracy_pct: number;
  under_2s_pct: number;
  mean_ms: number;
  p95_ms: number;
  total_cost_usd: number;
  avg_tokens: number;
  total_tokens?: number;
  llm_cost_usd?: number;
  router_cost_usd?: number;
  search_cost_usd?: number;
}

interface PipelineCategorySummary {
  category: string;
  n: number;
  kairo_passed: number;
  small_passed: number;
  large_passed: number;
  kairo_cost_usd: number;
  small_cost_usd: number;
  large_cost_usd: number;
}

interface PipelineResult {
  passed: boolean;
  wall_ms: number;
  under_sla: boolean;
  cost_usd: number;
  tokens: number;
  answer: string;
}

interface TestedQueryRow {
  id: string;
  category: string;
  query: string;
  expected: string;
  kairo: PipelineResult & { plan: string; verified: boolean; blocked: boolean; citations: number };
  always_small: PipelineResult & { model: string };
  always_large: PipelineResult & { model: string };
}

interface PipelineLiveReport {
  generated_at?: string;
  large_model?: string;
  small_model?: string;
  cost_basis?: string;
  summaries?: {
    always_small: PipelineSummaryRow;
    always_large: PipelineSummaryRow;
    kairo_adaptive: PipelineSummaryRow;
  };
  categories?: PipelineCategorySummary[];
  queries?: TestedQueryRow[];
}

interface V5BaselineSummary {
  name?: string;
  created_at?: string;
  router_model?: string;
  n_traces?: number;
  under_sla_pct?: number;
  wall_ms?: {
    mean_ms?: number;
    p50_ms?: number;
    p95_ms?: number;
    error_count?: number;
  };
  cost?: {
    total_equiv_usd?: number;
    llm_usd?: number;
    router_usd?: number;
    search_usd?: number;
  };
  tokens?: {
    mean_tokens?: number;
    retries_429_total?: number;
  };
}

interface CurrentStackInfo {
  decision_provider?: string;
  router_model?: string;
  fast_model?: string;
  fast_fallback_model?: string;
  reason_model?: string;
  reason_fallback_model?: string;
  verifier_model?: string;
  vision_model?: string;
  stt_model?: string;
  web_search_primary?: string;
  web_search_fallback?: string;
}

interface GateSplitMetrics {
  name: string;
  n: number;
  threshold: number;
  acc: number;
  precision: number;
  recall: number;
  f1: number;
  auc: number;
  fp: number;
  fn: number;
  silhouette_cosine: number;
  cpu_p50_ms: number;
  cpu_p95_ms: number;
}

interface GateModelReport {
  task: string;
  base_model: string;
  max_len: number;
  threshold: number;
  size_mb: number;
  val?: GateSplitMetrics;
  heldout_120?: GateSplitMetrics;
  kairo_42?: GateSplitMetrics;
}

const LANE_TITLES: Record<string, string> = {
  P0_BLOCK: "Security Shield",
  P1_VOI_CLARIFY: "Smart Clarification",
  P2_FAST_SINGLE: "Instant Reply",
  P3_WEB_FAST_SYNTH: "Live Web Grounded",
  P4_SPEC_PARALLEL_VERIFY: "Dual-Model Verified",
};

function Verdict({ passed }: { passed: boolean }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 text-[11.5px] font-medium ${
        passed ? "text-[#33d17a]" : "text-[#ff5555]"
      }`}
    >
      <span aria-hidden="true" className={`h-1.5 w-1.5 rounded-full ${passed ? "bg-[#33d17a]" : "bg-[#ff5555]"}`} />
      {passed ? "Pass" : "Fail"}
    </span>
  );
}

function fmtMs(ms: number | undefined): string {
  return typeof ms === "number" ? `${Math.round(ms).toLocaleString()} ms` : "—";
}

export function BenchmarksView() {
  const [activeTab, setActiveTab] = useState<BenchmarkTab>("pipeline");
  const [showTestedQueries, setShowTestedQueries] = useState(false);
  const [selectedCategory, setSelectedCategory] = useState<string>("All");
  const [showLiveOnly, setShowLiveOnly] = useState(false);
  const [report, setReport] = useState<Record<string, unknown> | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [expandedQueryId, setExpandedQueryId] = useState<string | null>(null);
  const [expandedLiveId, setExpandedLiveId] = useState<string | null>(null);
  const [liveRun, setLiveRun] = useState<Awaited<ReturnType<typeof runMiniBenchmark>> | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void fetchBenchmarksReport()
      .then(setReport)
      .catch(() => undefined)
      .finally(() => setLoaded(true));
  }, []);

  const handleRunLive = async () => {
    setShowLiveOnly(true);
    setRunning(true);
    setError(null);
    try {
      setLiveRun(await runMiniBenchmark());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Live benchmark run failed");
    } finally {
      setRunning(false);
    }
  };

  const pipelineLive = (report?.pipeline_live as PipelineLiveReport | undefined) ?? {};
  const v5Baseline = (report?.v5_baseline as V5BaselineSummary | undefined) ?? undefined;
  const currentStack = (report?.current_stack as CurrentStackInfo | undefined) ?? undefined;
  const summaries = pipelineLive.summaries;
  const testedQueries = pipelineLive.queries ?? [];
  const categoryList = ["All", ...Array.from(new Set(testedQueries.map((q) => q.category)))];
  const visibleQueries =
    selectedCategory === "All" ? testedQueries : testedQueries.filter((q) => q.category === selectedCategory);
  const embRouters =
    (report?.embedding_routers as { simple_gate?: GateModelReport; web_gate?: GateModelReport } | undefined) ?? {};
  const simpleGate = embRouters.simple_gate;
  const webGate = embRouters.web_gate;

  const pipelineRows: Array<{ key: string; label: string; sub: string; data?: PipelineSummaryRow; highlight?: boolean }> = [
    { key: "small", label: "Always-Small", sub: humanizeModelName(pipelineLive.small_model ?? "openai/gpt-oss-20b"), data: summaries?.always_small },
    { key: "large", label: "Always-Large", sub: humanizeModelName(pipelineLive.large_model ?? "deepseek/deepseek-chat-v3-0324"), data: summaries?.always_large },
    {
      key: "kairo",
      label: "KAIRO Adaptive (v4 historical)",
      sub: "adaptive routing + RAG + verify (Dec 8 run)",
      data: summaries?.kairo_adaptive,
      highlight: true,
    },
  ];

  const tabs: Array<{ id: BenchmarkTab; label: string; title: string; blurb: string }> = [
    {
      id: "pipeline",
      label: "Pipeline Benchmarks",
      title: "Pipeline Benchmarks",
      blurb: "Always-Small, Always-Large and KAIRO Adaptive compared on the same set of queries, run live.",
    },
    {
      id: "gates",
      label: "Embedding Gates",
      title: "Embedding Gates",
      blurb: "Local ONNX classifiers that decide, on CPU, whether a query needs the cloud router or live web search.",
    },
  ];
  const activeMeta = tabs.find((t) => t.id === activeTab) ?? tabs[0];

  const onTabKeyDown = (e: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    e.preventDefault();
    const next = (idx + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length;
    setActiveTab(tabs[next].id);
    document.getElementById(`bench-tab-${tabs[next].id}`)?.focus();
  };

  // Dedicated Live 5-Scenario Run view (shows ONLY the live run details when clicked)
  if (showLiveOnly) {
    return (
      <div className="relative z-10 mx-auto flex w-full max-w-[1080px] flex-1 flex-col gap-6 pb-[calc(2rem+env(safe-area-inset-bottom,0px))] pl-[max(1rem,env(safe-area-inset-left,0px))] pr-[max(1rem,env(safe-area-inset-right,0px))] pt-6 sm:pt-8 lg:px-6">
        <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
          <div>
            <button
              type="button"
              onClick={() => setShowLiveOnly(false)}
              className="mb-1 -ml-2 inline-flex min-h-[44px] select-none items-center gap-1.5 rounded-[6px] px-2 text-[12.5px] font-medium text-[#828794] transition-[color,background-color,transform] duration-150 hover:text-[#f5f6f8] active:scale-[0.98] active:bg-white/[0.04] active:text-[#f5f6f8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] sm:mb-2 sm:min-h-[32px]"
            >
              <ArrowUp size={14} className="-rotate-90" />
              <span>Back to Benchmarks</span>
            </button>
            <h1 className="text-[22px] font-medium tracking-[-0.02em] text-[#f5f6f8]">Live 5-Scenario Run</h1>
            <p className="mt-1 max-w-[70ch] text-[13.5px] leading-relaxed text-[#828794]">
              Five fixed queries, one per strategy, executed live through KAIRO right now. Open a row to inspect the query, answer, sources, and model calls.
            </p>
          </div>

          <button
            type="button"
            onClick={() => void handleRunLive()}
            disabled={running}
            className="inline-flex min-h-[44px] shrink-0 select-none items-center justify-center gap-2 self-start rounded-[8px] bg-[#0007cd] px-4 text-[13px] font-medium text-[#f5f6f8] transition-[background-color,transform] duration-150 hover:bg-[#1422e8] active:scale-[0.98] active:bg-[#0005a3] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] disabled:opacity-50 sm:h-[36px] sm:min-h-[36px] sm:self-auto"
          >
            <Play size={14} weight="fill" />
            {running ? "Running 5 scenarios…" : "Run again"}
          </button>
        </div>

        {error && (
          <div role="alert" className="rounded-[8px] border border-[#ff5555]/50 bg-[#2e1214] px-4 py-3 text-[13px] text-[#ff5555]">
            {error}
          </div>
        )}

        {running && !liveRun && (
          <div className="space-y-3 border-y border-[#1f222a] py-6">
            <p className="text-[13px] text-[#a6aab4]">Running the five scenarios live across KAIRO…</p>
            {[0, 1, 2, 3, 4].map((idx) => (
              <div key={idx} className="h-10 w-full animate-pulse rounded-[6px] bg-[#181a1f]" />
            ))}
          </div>
        )}

        {liveRun && (
          <div className="space-y-4">
            <p className="font-mono-tabular text-[12px] text-[#828794]">
              {liveRun.under_sla_pct}% under 2s SLA · avg {(liveRun.avg_ms / 1000).toFixed(2)}s · incurred $
              {liveRun.cases.reduce((acc, c) => acc + c.total_equiv_usd, 0).toFixed(5)}
              {running ? " · refreshing…" : ""}
            </p>

            <ul className="divide-y divide-[#1f222a] border-y border-[#1f222a]">
              {liveRun.cases.map((c) => {
                const isOpen = expandedLiveId === c.expected_plan;
                const matched = c.expected_plan === c.actual_plan;
                return (
                  <li key={c.expected_plan}>
                    <button
                      type="button"
                      aria-expanded={isOpen}
                      onClick={() => setExpandedLiveId(isOpen ? null : c.expected_plan)}
                      className="flex min-h-[44px] w-full select-none flex-col gap-2 px-1 py-3.5 text-left transition-colors hover:bg-white/[0.025] active:bg-white/[0.05] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#638cff] md:flex-row md:items-center md:justify-between md:gap-6"
                    >
                      <div className="min-w-0 flex-1">
                        <p className="text-[11.5px] text-[#828794]">
                          {LANE_TITLES[c.expected_plan] ?? c.expected_plan} · chose{" "}
                          <span className={matched ? "text-[#33d17a]" : "text-[#f5a524]"}>
                            {getPlanLabel(c.actual_plan as ExecutionPlan)}
                            {matched ? "" : " (differs from expected)"}
                          </span>
                        </p>
                        <p className="mt-1 break-words [overflow-wrap:anywhere] text-[13.5px] leading-snug text-[#f5f6f8]">{c.query}</p>
                      </div>
                      <div className="font-mono-tabular flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 text-[12px] text-[#a6aab4] md:gap-5">
                        <span>{c.wall_ms.toFixed(0)} ms</span>
                        <span>
                          {c.llm_calls} call{c.llm_calls === 1 ? "" : "s"}
                        </span>
                        <span>{c.blocked ? "Blocked" : `${Math.round(c.calibrated_conf * 100)}%`}</span>
                        <CaretDown
                          size={13}
                          aria-hidden="true"
                          className={`text-[#6d7280] transition-transform duration-200 ${isOpen ? "rotate-180" : ""}`}
                        />
                      </div>
                    </button>

                    {isOpen && (
                      <div className="space-y-4 border-t border-[#181a1f] px-1 py-4 text-[13px]">
                        <p className="max-w-[72ch] break-words leading-relaxed text-[#a6aab4]">
                          <span className="text-[#d2d6df]">What this tests:</span> {c.purpose}
                        </p>
                        <div>
                          <p className="text-[12px] text-[#828794]">Answer</p>
                          <div className="mt-1 max-w-[72ch] text-[13px] leading-[1.6] text-[#eceef2]">
                            <MarkdownMessage content={c.answer} />
                          </div>
                        </div>
                        <dl className="font-mono-tabular grid max-w-[640px] grid-cols-2 gap-x-6 gap-y-1.5 text-[12px] sm:grid-cols-3">
                          <div className="min-w-0"><dt className="text-[#6d7280]">Stop reason</dt><dd className="break-words [overflow-wrap:anywhere] text-[#d2d6df]">{c.stop_reason}</dd></div>
                          <div className="min-w-0"><dt className="text-[#6d7280]">Tokens</dt><dd className="text-[#d2d6df]">{c.total_tokens}</dd></div>
                          <div className="min-w-0"><dt className="text-[#6d7280]">Cost</dt><dd className="text-[#d2d6df]">${c.total_equiv_usd.toFixed(5)}</dd></div>
                          <div className="min-w-0"><dt className="text-[#6d7280]">Verified</dt><dd className="text-[#d2d6df]">{c.verified ? "Yes" : "No"}</dd></div>
                          <div className="min-w-0"><dt className="text-[#6d7280]">Escalated</dt><dd className="text-[#d2d6df]">{c.escalated ? "Yes" : "No"}</dd></div>
                          <div className="min-w-0"><dt className="text-[#6d7280]">Router skipped</dt><dd className="text-[#d2d6df]">{c.skipped_clef ? "Yes" : "No"}</dd></div>
                        </dl>
                        {c.citations.length > 0 && (
                          <p className="max-w-[72ch] break-words [overflow-wrap:anywhere] text-[12.5px] text-[#a6aab4]">
                            <span className="text-[#d2d6df]">Sources:</span> {c.citations.join(" · ")}
                          </p>
                        )}
                        {c.calls.length > 0 ? (
                          <div>
                            <p className="text-[12px] text-[#828794]">Model calls</p>
                            <ul className="font-mono-tabular mt-1 space-y-1 text-[12px] text-[#a6aab4]">
                              {c.calls.map((call, i) => (
                                <li key={i} className="break-words [overflow-wrap:anywhere]">
                                  {call.role} · {humanizeModelName(call.model)} · {call.wall_ms.toFixed(0)} ms{call.ok ? "" : " · failed"}
                                </li>
                              ))}
                            </ul>
                          </div>
                        ) : (
                          <p className="text-[12.5px] text-[#828794]">No model calls were made.</p>
                        )}
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="relative z-10 mx-auto flex w-full max-w-[1080px] flex-1 flex-col gap-6 pb-[calc(2rem+env(safe-area-inset-bottom,0px))] pl-[max(1rem,env(safe-area-inset-left,0px))] pr-[max(1rem,env(safe-area-inset-right,0px))] pt-6 sm:pt-8 lg:px-6">
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-start">
        <div>
          <h1 className="text-[22px] font-medium tracking-[-0.02em] text-[#f5f6f8]">Benchmarks & Reliability</h1>
          <p className="mt-1 max-w-[62ch] text-[13.5px] leading-relaxed text-[#828794]">
            What was tested, why, and the raw results.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void handleRunLive()}
          disabled={running}
          className="inline-flex min-h-[44px] shrink-0 select-none items-center justify-center gap-2 self-start rounded-[8px] bg-[#0007cd] px-4 text-[13px] font-medium text-[#f5f6f8] transition-[background-color,transform] duration-150 hover:bg-[#1422e8] active:scale-[0.98] active:bg-[#0005a3] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] disabled:opacity-50 sm:h-[36px] sm:min-h-[36px] sm:self-auto"
        >
          <Play size={14} weight="fill" />
          <span>Live 5-scenario run</span>
        </button>
      </div>

      {/* Segmented control: Pipeline Benchmarks & Embedding Gates */}
      <div className="-mx-4 overflow-x-auto overscroll-x-contain px-4 sm:-mx-1 sm:px-1">
        <div
          role="tablist"
          aria-label="Benchmark sections"
          className="inline-flex gap-[2px] rounded-[8px] border border-[#262932] bg-[#141518] p-[3px]"
        >
          {tabs.map((tab, idx) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                id={`bench-tab-${tab.id}`}
                role="tab"
                type="button"
                aria-selected={active}
                aria-controls="bench-panel"
                tabIndex={active ? 0 : -1}
                onClick={() => setActiveTab(tab.id)}
                onKeyDown={(e) => onTabKeyDown(e, idx)}
                className={`min-h-[44px] select-none whitespace-nowrap rounded-[6px] px-3.5 text-[13px] font-medium transition-[color,background-color,transform] duration-150 active:scale-[0.98] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] sm:h-[30px] sm:min-h-[30px] ${
                  active ? "bg-[#21242b] text-[#f5f6f8]" : "text-[#828794] hover:text-[#f5f6f8] active:bg-white/[0.04]"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </div>

      <section id="bench-panel" role="tabpanel" aria-labelledby={`bench-tab-${activeTab}`} className="space-y-6">
        <div>
          <h2 className="text-[16px] font-semibold text-[#f5f6f8]">{activeMeta.title}</h2>
          <p className="mt-1 max-w-[72ch] text-[13px] leading-relaxed text-[#828794]">{activeMeta.blurb}</p>
        </div>

        {/* PIPELINE BENCHMARKS */}
        {activeTab === "pipeline" && (
          <div className="space-y-6">
            {/* Active Production Stack (v5) & Verified 34-Query Run */}
            {(currentStack || v5Baseline?.n_traces) && (
              <div className="space-y-4 rounded-[12px] border border-[#242834] bg-[#141518]/90 p-4 sm:p-5">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <div>
                    <h3 className="text-[14.5px] font-semibold text-[#f5f6f8]">
                      Active Production Stack (v5)
                    </h3>
                    <p className="mt-0.5 text-[12.5px] text-[#828794]">
                      Live routing, failover, vision, STT, and search stack powering KAIRO right now.
                    </p>
                  </div>
                  {v5Baseline?.n_traces && (
                    <span className="font-mono-tabular rounded-full border border-[#33d17a]/30 bg-[#10281c] px-2.5 py-0.5 text-[11.5px] font-medium text-[#33d17a]">
                      {v5Baseline.under_sla_pct?.toFixed(1)}% under 2s · n={v5Baseline.n_traces}
                    </span>
                  )}
                </div>

                {v5Baseline?.wall_ms && (
                  <dl className="font-mono-tabular grid grid-cols-2 gap-x-6 gap-y-2.5 border-y border-[#1f222a] py-3 text-[12px] sm:grid-cols-4">
                    <div>
                      <dt className="font-sans text-[11px] text-[#6d7280]">Mean latency</dt>
                      <dd className="mt-0.5 text-[14px] text-[#f5f6f8]">{fmtMs(v5Baseline.wall_ms.mean_ms)}</dd>
                    </div>
                    <div>
                      <dt className="font-sans text-[11px] text-[#6d7280]">p50 / p95</dt>
                      <dd className="mt-0.5 text-[14px] text-[#f5f6f8]">
                        {fmtMs(v5Baseline.wall_ms.p50_ms)} / {fmtMs(v5Baseline.wall_ms.p95_ms)}
                      </dd>
                    </div>
                    <div>
                      <dt className="font-sans text-[11px] text-[#6d7280]">429 failovers caught</dt>
                      <dd className="mt-0.5 text-[14px] text-[#f5f6f8]">
                        {Math.round(v5Baseline.tokens?.retries_429_total ?? 0)} · {v5Baseline.wall_ms.error_count ?? 0} errors
                      </dd>
                    </div>
                    <div>
                      <dt className="font-sans text-[11px] text-[#6d7280]">Incurred cost ({v5Baseline.n_traces} runs)</dt>
                      <dd className="mt-0.5 text-[14px] text-[#f5f6f8]">
                        ${(v5Baseline.cost?.total_equiv_usd ?? 0).toFixed(5)}
                      </dd>
                    </div>
                  </dl>
                )}

                {currentStack && (
                  <dl className="grid gap-x-6 gap-y-2 text-[12.5px] sm:grid-cols-2 lg:grid-cols-3">
                    <div>
                      <dt className="text-[11px] text-[#6d7280]">Stage-1 Router</dt>
                      <dd className="text-[#e5e7ec]">{humanizeModelName(currentStack.router_model ?? "@cf/cloudflare/clef-omni")}</dd>
                    </div>
                    <div>
                      <dt className="text-[11px] text-[#6d7280]">Fast LLM + Failover</dt>
                      <dd className="text-[#e5e7ec]">
                        {humanizeModelName(currentStack.fast_model ?? "qwen/qwen3.8-27b")} →{" "}
                        {humanizeModelName(currentStack.fast_fallback_model ?? "sarvam-105b-conversations")}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-[11px] text-[#6d7280]">Reasoning LLM + Failover</dt>
                      <dd className="text-[#e5e7ec]">
                        {humanizeModelName(currentStack.reason_model ?? "openai/gpt-oss-120b")} →{" "}
                        {humanizeModelName(currentStack.reason_fallback_model ?? "deepseekv4.1-flash-1017-interactive")}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-[11px] text-[#6d7280]">Cross-Family Verifier</dt>
                      <dd className="text-[#e5e7ec]">{humanizeModelName(currentStack.verifier_model ?? "sarvam-105b-conversations")}</dd>
                    </div>
                    <div>
                      <dt className="text-[11px] text-[#6d7280]">Multimodal Vision</dt>
                      <dd className="text-[#e5e7ec]">{humanizeModelName(currentStack.vision_model ?? "deepseekv4.1-flash-1214")}</dd>
                    </div>
                    <div>
                      <dt className="text-[11px] text-[#6d7280]">Web Search & Live STT</dt>
                      <dd className="text-[#e5e7ec]">
                        {humanizeModelName(currentStack.web_search_primary ?? "firecrawl-instant")} (→{" "}
                        {humanizeModelName(currentStack.web_search_fallback ?? "tavily-fast")}) ·{" "}
                        {humanizeModelName(currentStack.stt_model ?? "deepgram:nova-3")}
                      </dd>
                    </div>
                  </dl>
                )}
              </div>
            )}

            <p className="max-w-[72ch] text-[13.5px] leading-[1.65] text-[#a6aab4]">
              Historical head-to-head comparison (Dec 8, 2026 v4 suite):{" "}
              <span className="text-[#f5f6f8]">Always-Small</span> and <span className="text-[#f5f6f8]">Always-Large</span> send the
              prompt straight to one model, with no retrieval or verification.{" "}
              <span className="text-[#f5f6f8]">KAIRO Adaptive</span> adds local safety gates, intent routing, log and document RAG, web
              search, and parallel cross-model verification when risk is high. Costs shown are the exact charges incurred during the{" "}
              <span className="font-mono-tabular text-[#d2d6df]">{summaries?.kairo_adaptive.n ?? testedQueries.length}</span>-query test run.
            </p>

            {summaries ? (
              <div className="space-y-2.5">
                <p className="text-[11px] text-[#6d7280] sm:hidden">Swipe table horizontally →</p>
                <div className="overflow-x-auto overscroll-x-contain border-y border-[#1f222a]">
                  <table className="w-full min-w-[560px] text-left text-[13px]">
                    <thead className="text-[12px] text-[#828794]">
                      <tr>
                        <th scope="col" className="whitespace-nowrap py-2.5 pr-4 font-medium">Pipeline</th>
                        <th scope="col" className="whitespace-nowrap px-2.5 py-2.5 text-right font-medium sm:px-3">Accuracy</th>
                        <th scope="col" className="whitespace-nowrap px-2.5 py-2.5 text-right font-medium sm:px-3">Under 2s</th>
                        <th scope="col" className="whitespace-nowrap px-2.5 py-2.5 text-right font-medium sm:px-3">Mean</th>
                        <th scope="col" className="whitespace-nowrap px-2.5 py-2.5 text-right font-medium sm:px-3">p95</th>
                        <th scope="col" className="whitespace-nowrap px-2.5 py-2.5 text-right font-medium sm:px-3">Avg tokens</th>
                        <th scope="col" className="whitespace-nowrap py-2.5 pl-2.5 text-right font-medium sm:pl-3">Incurred cost</th>
                      </tr>
                    </thead>
                    <tbody className="font-mono-tabular divide-y divide-[#181a1f]">
                      {pipelineRows.map((row) => (
                        <tr key={row.key} className={row.highlight ? "bg-white/[0.03]" : undefined}>
                          <td className="py-3 pr-4 font-sans">
                            <span className={row.highlight ? "font-semibold text-[#f5f6f8]" : "text-[#d2d6df]"}>{row.label}</span>
                            <span className="mt-0.5 block text-[11.5px] text-[#6d7280]">{row.sub}</span>
                          </td>
                          <td className={`whitespace-nowrap px-2.5 py-3 text-right sm:px-3 ${row.highlight ? "font-semibold text-[#f5f6f8]" : "text-[#d2d6df]"}`}>
                            {row.data ? `${row.data.accuracy_pct}%` : "—"}
                          </td>
                          <td className="whitespace-nowrap px-2.5 py-3 text-right text-[#d2d6df] sm:px-3">{row.data ? `${row.data.under_2s_pct}%` : "—"}</td>
                          <td className="whitespace-nowrap px-2.5 py-3 text-right text-[#d2d6df] sm:px-3">{fmtMs(row.data?.mean_ms)}</td>
                          <td className="whitespace-nowrap px-2.5 py-3 text-right text-[#d2d6df] sm:px-3">{fmtMs(row.data?.p95_ms)}</td>
                          <td className="whitespace-nowrap px-2.5 py-3 text-right text-[#d2d6df] sm:px-3">{row.data?.avg_tokens ?? "—"}</td>
                          <td className="whitespace-nowrap py-3 pl-2.5 text-right text-[#d2d6df] sm:pl-3">
                            {row.data && typeof row.data.total_cost_usd === "number"
                              ? `$${row.data.total_cost_usd.toFixed(5)}`
                              : "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {summaries.kairo_adaptive.llm_cost_usd !== undefined && (
                  <p className="font-mono-tabular text-[11.5px] text-[#828794]">
                    KAIRO incurred breakdown across {summaries.kairo_adaptive.n} runs: LLM $
                    {summaries.kairo_adaptive.llm_cost_usd.toFixed(5)} · Router $
                    {(summaries.kairo_adaptive.router_cost_usd ?? 0).toFixed(5)} · Web search $
                    {(summaries.kairo_adaptive.search_cost_usd ?? 0).toFixed(5)}
                  </p>
                )}

                {pipelineLive.categories && pipelineLive.categories.length > 0 && (
                  <div className="pt-3">
                    <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
                      <h3 className="text-[13px] font-medium text-[#f5f6f8]">Breakdown by production category</h3>
                      <span className="text-[11.5px] text-[#6d7280]">Select a category to inspect its queries</span>
                    </div>
                    <p className="mb-1.5 text-[11px] text-[#6d7280] sm:hidden">Swipe table horizontally →</p>
                    <div className="overflow-x-auto overscroll-x-contain border-y border-[#1f222a]">
                      <table className="w-full min-w-[520px] text-left text-[12.5px]">
                        <thead className="text-[11.5px] text-[#828794]">
                          <tr>
                            <th scope="col" className="whitespace-nowrap py-2 pr-4 font-medium">Category</th>
                            <th scope="col" className="whitespace-nowrap px-2.5 py-2 text-right font-medium sm:px-3">Queries</th>
                            <th scope="col" className="whitespace-nowrap px-2.5 py-2 text-right font-medium sm:px-3">Always-Small</th>
                            <th scope="col" className="whitespace-nowrap px-2.5 py-2 text-right font-medium sm:px-3">Always-Large</th>
                            <th scope="col" className="whitespace-nowrap px-2.5 py-2 text-right font-medium sm:px-3">KAIRO Adaptive</th>
                            <th scope="col" className="whitespace-nowrap py-2 pl-2.5 text-right font-medium sm:pl-3">KAIRO cost</th>
                          </tr>
                        </thead>
                        <tbody className="font-mono-tabular divide-y divide-[#181a1f]">
                          {pipelineLive.categories.map((cat) => {
                            const openCat = () => {
                              setSelectedCategory(cat.category);
                              setShowTestedQueries(true);
                            };
                            return (
                              <tr
                                key={cat.category}
                                role="button"
                                tabIndex={0}
                                onClick={openCat}
                                onKeyDown={(e) => {
                                  if (e.key === "Enter" || e.key === " ") {
                                    e.preventDefault();
                                    openCat();
                                  }
                                }}
                                className="cursor-pointer transition-colors hover:bg-white/[0.03] active:bg-white/[0.06] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#638cff]"
                              >
                                <td className="whitespace-nowrap py-3 pr-4 font-sans text-[#d2d6df] underline-offset-2 sm:py-2.5">
                                  {cat.category}
                                </td>
                                <td className="whitespace-nowrap px-2.5 py-3 text-right text-[#828794] sm:px-3 sm:py-2.5">{cat.n}</td>
                                <td className="whitespace-nowrap px-2.5 py-3 text-right text-[#a6aab4] sm:px-3 sm:py-2.5">
                                  {cat.small_passed}/{cat.n}
                                </td>
                                <td className="whitespace-nowrap px-2.5 py-3 text-right text-[#a6aab4] sm:px-3 sm:py-2.5">
                                  {cat.large_passed}/{cat.n}
                                </td>
                                <td className="whitespace-nowrap px-2.5 py-3 text-right font-medium text-[#f5f6f8] sm:px-3 sm:py-2.5">
                                  {cat.kairo_passed}/{cat.n}
                                </td>
                                <td className="whitespace-nowrap py-3 pl-2.5 text-right text-[#d2d6df] sm:pl-3 sm:py-2.5">${cat.kairo_cost_usd.toFixed(5)}</td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <p className="border-y border-[#1f222a] py-6 text-[13px] text-[#828794]">
                {loaded ? "No live pipeline benchmark has been saved yet, so there are no numbers to show." : "Loading benchmark results…"}
              </p>
            )}

            {/* Collapsed bar inside Pipeline Benchmarks to toggle Tested Queries */}
            <div className="border-y border-[#1f222a]">
              <button
                type="button"
                aria-expanded={showTestedQueries}
                aria-controls="pipeline-tested-queries"
                onClick={() => setShowTestedQueries((v) => !v)}
                className="flex min-h-[44px] w-full select-none items-center justify-between gap-4 px-2 py-3 text-left transition-colors hover:bg-white/[0.025] active:bg-white/[0.05] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#638cff]"
              >
                <div className="flex flex-wrap items-baseline gap-2.5">
                  <span className="text-[13.5px] font-medium text-[#f5f6f8]">
                    Show tested queries ({testedQueries.length})
                  </span>
                  <span className="text-[12px] text-[#828794]">
                    {showTestedQueries
                      ? "Collapse"
                      : "Inspect all prompts and side-by-side answers"}
                  </span>
                </div>
                <CaretDown
                  size={14}
                  aria-hidden="true"
                  className={`shrink-0 text-[#828794] transition-transform duration-200 ${
                    showTestedQueries ? "rotate-180" : ""
                  }`}
                />
              </button>

              {showTestedQueries && (
                <div id="pipeline-tested-queries" className="border-t border-[#1f222a]">
                  {testedQueries.length === 0 ? (
                    <p className="px-2 py-5 text-[13px] text-[#828794]">
                      {loaded ? "No tested queries have been saved yet." : "Loading tested queries…"}
                    </p>
                  ) : (
                    <>
                      <div className="flex snap-x snap-mandatory scroll-px-2 items-center gap-1.5 overflow-x-auto overscroll-x-contain border-b border-[#181a1f] px-2 py-2 sm:flex-wrap sm:overflow-visible sm:py-2.5">
                        {categoryList.map((cat) => {
                          const count =
                            cat === "All" ? testedQueries.length : testedQueries.filter((q) => q.category === cat).length;
                          const active = selectedCategory === cat;
                          return (
                            <button
                              key={cat}
                              type="button"
                              onClick={() => setSelectedCategory(cat)}
                              className={`min-h-[44px] shrink-0 snap-start select-none whitespace-nowrap rounded-[6px] px-3 py-1 text-[12px] font-medium transition-[color,background-color,transform] duration-150 active:scale-[0.98] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] sm:min-h-[30px] sm:px-2.5 sm:text-[11.5px] ${
                                active
                                  ? "bg-[#21242b] text-[#f5f6f8]"
                                  : "text-[#828794] hover:bg-white/[0.03] hover:text-[#d2d6df] active:bg-white/[0.06]"
                              }`}
                            >
                              {cat} <span className="font-mono-tabular text-[#6d7280]">({count})</span>
                            </button>
                          );
                        })}
                      </div>
                      <ul className="divide-y divide-[#1f222a]">
                        {visibleQueries.map((row) => {
                          const isOpen = expandedQueryId === row.id;
                        return (
                          <li key={row.id}>
                            <button
                              type="button"
                              aria-expanded={isOpen}
                              aria-controls={`bench-q-${row.id}`}
                              onClick={() => setExpandedQueryId(isOpen ? null : row.id)}
                              className="flex min-h-[44px] w-full select-none flex-col gap-3 px-2 py-3.5 text-left transition-colors hover:bg-white/[0.025] active:bg-white/[0.05] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#638cff] md:flex-row md:items-center md:justify-between md:gap-6"
                            >
                              <div className="min-w-0 flex-1">
                                <p className="text-[11.5px] text-[#828794]">
                                  <span className="font-mono-tabular">{row.id}</span> · {row.category} ·{" "}
                                  <span className="text-[#a6aab4]">{getPlanLabel(row.kairo.plan as ExecutionPlan)}</span>
                                </p>
                                <p className="mt-1 break-words [overflow-wrap:anywhere] text-[13.5px] leading-snug text-[#f5f6f8]">{row.query}</p>
                              </div>

                              <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2 sm:gap-5">
                                {[
                                  { label: "Small", ok: row.always_small.passed },
                                  { label: "Large", ok: row.always_large.passed },
                                  { label: "KAIRO", ok: row.kairo.passed },
                                ].map((v) => (
                                  <span key={v.label} className="flex w-[60px] flex-col gap-0.5 sm:w-[64px]">
                                    <span className="text-[10.5px] text-[#6d7280]">{v.label}</span>
                                    <Verdict passed={v.ok} />
                                  </span>
                                ))}
                                <CaretDown
                                  size={13}
                                  aria-hidden="true"
                                  className={`text-[#6d7280] transition-transform duration-200 ${isOpen ? "rotate-180" : ""}`}
                                />
                              </div>
                            </button>

                            {isOpen && (
                              <div id={`bench-q-${row.id}`} className="border-t border-[#181a1f] px-2 py-4">
                                <p className="max-w-[72ch] break-words pb-4 text-[12.5px] leading-relaxed text-[#a6aab4]">
                                  <span className="text-[#d2d6df]">Expected:</span> {row.expected}
                                </p>
                                <div className="grid gap-5 lg:grid-cols-3 lg:gap-0 lg:divide-x lg:divide-[#1f222a]">
                                  {[
                                    { name: "Always-Small", r: row.always_small, strong: false },
                                    { name: "Always-Large", r: row.always_large, strong: false },
                                    { name: "KAIRO Adaptive", r: row.kairo, strong: true },
                                  ].map(({ name, r, strong }, i) => (
                                    <div key={name} className={i > 0 ? "min-w-0 lg:pl-5" : "min-w-0 lg:pr-5"}>
                                      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
                                        <span className={`text-[12.5px] font-medium ${strong ? "text-[#f5f6f8]" : "text-[#a6aab4]"}`}>
                                          {name}
                                        </span>
                                        <span className="font-mono-tabular text-[11.5px] text-[#828794]">
                                          {fmtMs(r.wall_ms)} · ${r.cost_usd.toFixed(5)}
                                        </span>
                                      </div>
                                      <div className="mt-1">
                                        <Verdict passed={r.passed} />
                                      </div>
                                      <div className={`mt-2 max-w-[48ch] text-[13px] leading-[1.6] ${strong ? "text-[#eceef2]" : "text-[#a6aab4]"}`}>
                                        <MarkdownMessage content={r.answer} />
                                      </div>
                                    </div>
                                  ))}
                                </div>
                              </div>
                            )}
                          </li>
                        );
                      })}
                      </ul>
                    </>
                  )}
                </div>
              )}
            </div>
          </div>
        )}

        {/* EMBEDDING GATES */}
        {activeTab === "gates" && (
          <div className="space-y-8">
            <div className="max-w-[72ch] space-y-3 break-words text-[13.5px] leading-[1.65] text-[#a6aab4]">
              <p>
                Both gates are INT8 ONNX classifiers on <span className="font-mono-tabular text-[#d2d6df]">bge-small-en-v1.5</span>{" "}
                (384-dimension embeddings). They run on CPU, in parallel, during Stage 1 — before any cloud model is called.
              </p>
              <dl className="space-y-3">
                <div>
                  <dt className="font-medium text-[#f5f6f8]">Instant fast-path gate</dt>
                  <dd>
                    Spots simple, timeless questions so KAIRO can skip the cloud router and answer with a small model directly. The same
                    encoder also produces the vectors for local document retrieval.
                  </dd>
                </div>
                <div>
                  <dt className="font-medium text-[#f5f6f8]">Live web-intent gate</dt>
                  <dd>
                    Detects questions about current events or prices and starts the web search immediately, in parallel with routing, so
                    retrieval adds no serial wait.
                  </dd>
                </div>
                <div>
                  <dt className="font-medium text-[#f5f6f8]">Reliability calibrator</dt>
                  <dd>
                    A logistic model fit on 132 real runs. After an answer is produced, it turns 14 execution signals into a confidence
                    score that decides whether to accept, escalate, or abstain.
                  </dd>
                </div>
              </dl>
            </div>

            {!simpleGate && !webGate ? (
              <p className="border-y border-[#1f222a] py-6 text-[13px] text-[#828794]">
                {loaded ? "No embedding gate report was found on the server." : "Loading gate results…"}
              </p>
            ) : (
              <div className="grid gap-8 border-y border-[#1f222a] py-6 lg:grid-cols-2 lg:gap-0 lg:divide-x lg:divide-[#1f222a]">
                {[
                  { title: "Instant fast-path gate", subtitle: "kairo-embed-simple-gate", data: simpleGate },
                  { title: "Live web-intent gate", subtitle: "kairo-embed-web-gate", data: webGate },
                ].map(({ title, subtitle, data }, idx) => (
                  <div key={title} className={idx === 0 ? "min-w-0 lg:pr-8" : "min-w-0 lg:pl-8"}>
                    <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
                      <div className="min-w-0">
                        <h3 className="text-[14px] font-semibold text-[#f5f6f8]">{title}</h3>
                        <p className="font-mono-tabular break-words text-[11.5px] text-[#828794]">{subtitle}</p>
                      </div>
                      {data && (
                        <p className="font-mono-tabular shrink-0 text-[11.5px] text-[#828794]">
                          {data.size_mb} MB · threshold {data.threshold}
                        </p>
                      )}
                    </div>

                    <p className="mt-2.5 text-[11px] text-[#6d7280] sm:hidden">Swipe table horizontally →</p>
                    <div className="mt-1.5 overflow-x-auto overscroll-x-contain sm:mt-3">
                      <table className="w-full min-w-[430px] text-left text-[12.5px]">
                        <thead className="text-[11.5px] text-[#828794]">
                          <tr>
                            <th scope="col" className="whitespace-nowrap py-1.5 pr-2 font-medium">Dataset</th>
                            <th scope="col" className="whitespace-nowrap px-2 py-1.5 text-right font-medium">N</th>
                            <th scope="col" className="whitespace-nowrap px-2 py-1.5 text-right font-medium">Acc</th>
                            <th scope="col" className="whitespace-nowrap px-2 py-1.5 text-right font-medium">F1</th>
                            <th scope="col" className="whitespace-nowrap px-2 py-1.5 text-right font-medium">AUC</th>
                            <th scope="col" className="whitespace-nowrap py-1.5 pl-2 text-right font-medium">CPU p50 / p95</th>
                          </tr>
                        </thead>
                        <tbody className="font-mono-tabular divide-y divide-[#181a1f]">
                          {[
                            { label: "Validation", s: data?.val },
                            { label: "Held-out 120", s: data?.heldout_120 },
                            { label: "KAIRO-42", s: data?.kairo_42 },
                          ]
                            .filter((x): x is { label: string; s: GateSplitMetrics } => Boolean(x.s))
                            .map(({ label, s }) => (
                              <tr key={label}>
                                <td className="whitespace-nowrap py-2 pr-2 font-sans text-[#d2d6df]">{label}</td>
                                <td className="whitespace-nowrap px-2 py-2 text-right text-[#828794]">{s.n}</td>
                                <td className="whitespace-nowrap px-2 py-2 text-right text-[#f5f6f8]">{s.acc.toFixed(1)}%</td>
                                <td className="whitespace-nowrap px-2 py-2 text-right text-[#f5f6f8]">{s.f1.toFixed(1)}%</td>
                                <td className="whitespace-nowrap px-2 py-2 text-right text-[#f5f6f8]">{s.auc.toFixed(3)}</td>
                                <td className="whitespace-nowrap py-2 pl-2 text-right text-[#a6aab4]">
                                  {s.cpu_p50_ms.toFixed(1)} / {s.cpu_p95_ms.toFixed(1)} ms
                                </td>
                              </tr>
                            ))}
                        </tbody>
                      </table>
                    </div>

                    {data?.heldout_120 && (
                      <p className="font-mono-tabular mt-3 text-[11.5px] leading-relaxed text-[#828794]">
                        Held-out: precision {data.heldout_120.precision.toFixed(1)}% · recall {data.heldout_120.recall.toFixed(1)}% ·
                        false positives {data.heldout_120.fp} · false negatives {data.heldout_120.fn}
                      </p>
                    )}
                  </div>
                ))}
              </div>
            )}

            <p className="font-mono-tabular text-[12px] text-[#828794]">
              Reliability calibrator · ECE 0.0004 · ROC-AUC 0.715 · &lt;1 ms CPU
            </p>
          </div>
        )}
      </section>
    </div>
  );
}
