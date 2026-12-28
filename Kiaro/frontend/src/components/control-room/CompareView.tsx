import { useState } from "react";
import { Play } from "@phosphor-icons/react";
import { runCompare } from "../../api/client";
import { getPlanLabel } from "../../lib/dagMapper";
import { humanizeModelName } from "../../lib/modelLabels";
import type { CompareResponse, PolicyMode, TelemetryTrace } from "../../types/kairo";
import { MarkdownMessage } from "../ui/MarkdownMessage";
import { PROMPT_SUGGESTIONS } from "./ConversationStream";
import { ExecutionDagButton } from "./ExecutionDagButton";

interface CompareViewProps {
  policyMode: PolicyMode;
  selectedTraceId?: string | null;
  onInspectDag: (trace: TelemetryTrace) => void;
}

export function CompareView({
  policyMode,
  selectedTraceId,
  onInspectDag,
}: CompareViewProps) {
  const [query, setQuery] = useState(PROMPT_SUGGESTIONS[2].query);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<CompareResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleRun = async (overrideQuery?: string) => {
    const q = (overrideQuery ?? query).trim();
    if (!q || loading) return;
    if (overrideQuery !== undefined) setQuery(overrideQuery);
    setLoading(true);
    setError(null);
    try {
      const res = await runCompare(q, "FIXED_LARGE_DIRECT", policyMode);
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Comparison failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="mx-auto flex w-full max-w-[1080px] flex-1 flex-col gap-6 pb-[calc(2rem+env(safe-area-inset-bottom,0px))] pl-[max(1rem,env(safe-area-inset-left,0px))] pr-[max(1rem,env(safe-area-inset-right,0px))] pt-6 sm:pt-8 lg:px-6">
      <div>
        <h1 className="text-[22px] font-medium tracking-[-0.02em] text-[#f5f6f8]">
          KAIRO Adaptive vs. Fixed Large Model
        </h1>
        <p className="mt-1 text-[13.5px] text-[#828794]">
          Compare KAIRO's adaptive routing, RAG, and parallel verification against a plain{" "}
          <span className="font-mono-tabular break-words text-[#d2d6df]">Input → Large Model → Output</span> pipeline.
        </p>
      </div>

      {/* Controls */}
      <div className="flex flex-col gap-3">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void handleRun();
          }}
          className="flex flex-col gap-2.5 sm:flex-row sm:items-center"
        >
          <input
            type="text"
            enterKeyHint="go"
            autoCapitalize="sentences"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Enter a prompt to compare..."
            aria-label="Prompt to compare"
            className="min-h-[44px] flex-1 rounded-[8px] border border-[#242730] bg-[#141518] px-3.5 text-[16px] text-[#f5f6f8] placeholder-[#828794] focus:border-[#638cff] focus:outline-none sm:h-[40px] sm:min-h-[40px] sm:text-[13.5px]"
          />
          <button
            type="submit"
            disabled={loading}
            className="inline-flex min-h-[44px] shrink-0 select-none items-center justify-center gap-2 rounded-[8px] bg-[#0007cd] px-4 text-[13px] font-medium text-[#f5f6f8] transition-[background-color,transform] duration-150 hover:bg-[#1422e8] active:scale-[0.98] active:bg-[#0005a3] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] disabled:opacity-50 sm:h-[40px] sm:min-h-[40px]"
          >
            <Play size={14} weight="fill" />
            {loading ? "Comparing..." : "Run Compare"}
          </button>
        </form>

        {/* Quick Easy / Medium / Hard Presets */}
        <div className="-mx-4 flex snap-x snap-mandatory scroll-px-4 items-center gap-2 overflow-x-auto overscroll-x-contain px-4 pb-1 sm:mx-0 sm:flex-wrap sm:overflow-visible sm:px-0 sm:pb-0">
          <span className="shrink-0 snap-start text-[11.5px] text-[#5a5e68]">Try:</span>
          {PROMPT_SUGGESTIONS.map((item) => (
            <button
              key={item.tier}
              type="button"
              disabled={loading}
              onClick={() => void handleRun(item.query)}
              className="min-h-[44px] shrink-0 snap-start select-none whitespace-nowrap rounded-full border border-[#22252e] bg-[#141518] px-3.5 py-1.5 text-[12px] text-[#a6aab4] transition-[border-color,color,background-color,transform] duration-150 hover:border-[#363b47] hover:text-[#f5f6f8] active:scale-[0.98] active:border-[#4b5162] active:bg-[#1c1e26] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] disabled:opacity-50 sm:min-h-[34px] sm:whitespace-normal sm:px-3 sm:py-1"
            >
              <span className="font-medium text-[#f5f6f8]">{item.tier}:</span> {item.pipeline}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="break-words [overflow-wrap:anywhere] rounded-[8px] border border-[#ff5555]/50 bg-[#2e1214] px-4 py-3 text-[13px] text-[#ff5555]"
        >
          {error}
        </div>
      )}

      {loading && !result && (
        <div className="grid gap-6 border-t border-[#1f222a] pt-6 lg:grid-cols-2">
          {[0, 1].map((idx) => (
            <div
              key={idx}
              className="space-y-3 rounded-[12px] border border-[#1f222a] bg-[#141518] p-5"
            >
              <div className="h-4 w-1/3 animate-pulse rounded bg-[#1f222a]" />
              <div className="h-3 w-2/3 animate-pulse rounded bg-[#1a1c22]" />
              <div className="h-3 w-full animate-pulse rounded bg-[#1a1c22]" />
              <div className="h-3 w-4/5 animate-pulse rounded bg-[#1a1c22]" />
            </div>
          ))}
        </div>
      )}

      {result && (
        <div className="space-y-5 border-t border-[#1f222a] pt-5">
          {/* Show delta strip only when KAIRO is faster; otherwise let the viewer judge both answers directly */}
          {result.latency_delta_ms >= 0 && (
            <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-[13px]">
              <span className="font-mono-tabular text-[#33d17a]">
                {result.latency_delta_ms.toFixed(0)} ms faster ({result.latency_saved_pct.toFixed(1)}%)
              </span>
              {result.cost_saved_pct >= 0 && (
                <span className="font-mono-tabular text-[#33d17a]">
                  Cloud cost delta: {result.cost_saved_pct.toFixed(1)}% saved
                </span>
              )}
              <span className="font-mono-tabular text-[#828794]">
                Token delta: {result.tokens_delta}
              </span>
            </div>
          )}

          {/* 2-Column Side-by-Side Comparison */}
          <div className="grid gap-6 lg:grid-cols-2">
            {/* KAIRO Adaptive */}
            <article className="flex min-w-0 flex-col justify-between rounded-[12px] border border-[#638cff]/35 bg-[#141518]/90 p-4 sm:p-5">
              <div className="min-w-0">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <div className="min-w-0">
                    <h2 className="text-[15px] font-semibold text-[#f5f6f8]">KAIRO Adaptive</h2>
                    <p className="break-words text-[12px] text-[#638cff]">{getPlanLabel(result.kairo.plan)}</p>
                  </div>
                  <span
                    className={`font-mono-tabular shrink-0 rounded-full border px-2.5 py-0.5 text-[11px] ${
                      result.kairo.under_sla
                        ? "border-[#33d17a]/35 bg-[#10281c] text-[#33d17a]"
                        : "border-[#f5a524]/35 bg-[#2b1f0d] text-[#f5a524]"
                    }`}
                  >
                    {(result.kairo.wall_ms / 1000).toFixed(2)}s
                  </span>
                </div>

                <div className="font-mono-tabular mt-2.5 flex flex-wrap gap-x-4 gap-y-1 text-[11.5px] text-[#828794]">
                  <span>{result.kairo.total_tokens} tokens</span>
                  <span>${result.kairo.cost.total_equiv_usd.toFixed(5)}</span>
                  <span>{result.kairo.llm_calls} model calls</span>
                  <span>{Math.round(result.kairo.confidence.calibrated * 100)}% reliability</span>
                </div>

                <div className="mt-4 max-w-[65ch] text-[14.5px] leading-[1.68] text-[#eceef2]">
                  <MarkdownMessage content={result.kairo.answer} />
                </div>
              </div>

              <div className="mt-5 flex flex-wrap items-center justify-between gap-2.5 border-t border-[#1f222a] pt-3.5">
                <ExecutionDagButton
                  active={selectedTraceId === result.kairo.trace_id}
                  onClick={() => onInspectDag(result.kairo)}
                />
                <span className="font-mono-tabular text-[11.5px] text-[#828794]">
                  {result.kairo.verified
                    ? "Parallel verified"
                    : result.kairo.citations.length > 0
                    ? `${result.kairo.citations.length} RAG sources`
                    : "Fast path"}
                </span>
              </div>
            </article>

            {/* Fixed Large Model (Input -> Large Model -> Output) */}
            <article className="flex min-w-0 flex-col justify-between rounded-[12px] border border-[#22252e] bg-[#141518]/90 p-4 sm:p-5">
              <div className="min-w-0">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <div className="min-w-0">
                    <h2 className="text-[15px] font-medium text-[#f5f6f8]">Fixed Large Model</h2>
                    <p className="font-mono-tabular break-words text-[11.5px] text-[#828794]">
                      Input → Large Model → Output
                    </p>
                  </div>
                  <span
                    className={`font-mono-tabular shrink-0 rounded-full border px-2.5 py-0.5 text-[11px] ${
                      result.baseline.under_sla
                        ? "border-[#262932] bg-[#181a1f] text-[#f5f6f8]"
                        : "border-[#ff5555]/35 bg-[#2e1214] text-[#ff5555]"
                    }`}
                  >
                    {(result.baseline.wall_ms / 1000).toFixed(2)}s
                  </span>
                </div>

                <div className="font-mono-tabular mt-2.5 flex flex-wrap gap-x-4 gap-y-1 text-[11.5px] text-[#828794]">
                  <span>{result.baseline.total_tokens} tokens</span>
                  <span>${result.baseline.total_equiv_usd.toFixed(5)}</span>
                  <span>{result.baseline.llm_calls} model call</span>
                  <span>No RAG · Unverified</span>
                </div>

                <div className="mt-4 max-w-[65ch] text-[14.5px] leading-[1.68] text-[#a6aab4]">
                  <MarkdownMessage content={result.baseline.answer} />
                </div>
              </div>

              <div className="mt-5 flex flex-wrap items-center justify-between gap-2.5 border-t border-[#1f222a] pt-3.5">
                {result.baseline.trace ? (
                  <ExecutionDagButton
                    active={selectedTraceId === result.baseline.trace.trace_id}
                    onClick={() => onInspectDag(result.baseline.trace!)}
                  />
                ) : (
                  <span className="text-[12px] text-[#5a5e68]">No trace available</span>
                )}
                <span className="font-mono-tabular text-[11.5px] text-[#828794]">
                  {humanizeModelName(
                    result.baseline.trace?.calls?.[0]?.model || "deepseek/deepseek-chat-v3-0324"
                  )}
                </span>
              </div>
            </article>
          </div>
        </div>
      )}
    </div>
  );
}
