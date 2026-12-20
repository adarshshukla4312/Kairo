import { useEffect, useMemo, useState } from "react";
import { createPortal } from "react-dom";
import { CaretRight, GitBranch, X } from "@phosphor-icons/react";
import { AnimatePresence, motion, useIsPresent, useReducedMotion } from "motion/react";
import type { TelemetryTrace } from "@/types/kairo";
import { getPlanLabel } from "@/lib/dagMapper";
import { mapTraceToTimeline } from "@/lib/timelineMapper";
import { AgentTrace } from "@/components/ui/agent-trace";
import { cn } from "@/lib/utils";

const DRAWER_EASE = [0.32, 0.72, 0, 1] as const;
const STEP_EASE = [0.23, 1, 0.32, 1] as const;

function DagScrim({ onClose, reduceMotion }: { onClose: () => void; reduceMotion: boolean }) {
  const isPresent = useIsPresent();
  return (
    <motion.div
      aria-hidden="true"
      initial={reduceMotion ? false : { opacity: 0 }}
      animate={{ opacity: 1, transition: { duration: reduceMotion ? 0.1 : 0.24, ease: DRAWER_EASE } }}
      exit={{
        opacity: 0,
        pointerEvents: "none",
        transition: {
          opacity: { duration: reduceMotion ? 0.1 : 0.2, ease: DRAWER_EASE },
          pointerEvents: { duration: 0 },
        },
      }}
      onClick={isPresent ? onClose : undefined}
      className={cn(
        "fixed inset-0 bg-black/50 backdrop-blur-[10px] backdrop-saturate-75",
        !isPresent && "pointer-events-none"
      )}
    />
  );
}

interface ExecutionDagSidebarProps {
  trace: TelemetryTrace | null;
  onClose: () => void;
}

export function ExecutionDagSidebar({ trace, onClose }: ExecutionDagSidebarProps) {
  const [selectedSpanId, setSelectedSpanId] = useState<string | null>(null);
  const [mobilePane, setMobilePane] = useState<"details" | "steps">("details");
  const reduceMotion = useReducedMotion();

  const timeline = useMemo(() => (trace ? mapTraceToTimeline(trace) : null), [trace]);

  useEffect(() => {
    if (timeline) {
      setSelectedSpanId(timeline.defaultSelectedId);
      setMobilePane("details");
    }
  }, [timeline]);

  useEffect(() => {
    if (!trace) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [trace, onClose]);

  const activeId =
    timeline && selectedSpanId && timeline.detailsById[selectedSpanId]
      ? selectedSpanId
      : timeline?.defaultSelectedId ?? "";
  const activeDetail = timeline ? timeline.detailsById[activeId] : undefined;
  const orderedIds = timeline ? timeline.orderedSteps.map((s) => s.id) : [];
  const stepIndex = Math.max(0, orderedIds.indexOf(activeId));
  const stepCount = orderedIds.length;

  const planLabel = trace
    ? getPlanLabel(trace.plan, trace.tool_outputs?.baseline_arch as string | undefined)
    : "";
  const statusLabel = trace
    ? trace.blocked
      ? "0 AI calls"
      : (trace.tool_outputs?.baseline_arch as string | undefined) === "FIXED_LARGE_DIRECT"
        ? "Unverified baseline"
        : `${Math.round(trace.confidence.calibrated * 100)}% confidence`
    : "";

  const goStep = (delta: number) => {
    if (stepCount === 0) return;
    const nextIdx = (stepIndex + delta + stepCount) % stepCount;
    setSelectedSpanId(orderedIds[nextIdx]);
  };

  const overlay = (
    <AnimatePresence>
      {trace && timeline && (
        <motion.div
          key="execution-dag-overlay"
          initial="hidden"
          animate="visible"
          exit="exit"
          variants={{
            hidden: { pointerEvents: "auto" },
            visible: {
              pointerEvents: "auto",
              transition: { pointerEvents: { duration: 0 } },
            },
            exit: {
              pointerEvents: "none",
              transition: {
                duration: reduceMotion ? 0.1 : 0.2,
                ease: DRAWER_EASE,
                pointerEvents: { duration: 0 },
              },
            },
          }}
          className="fixed inset-0 z-50 flex justify-end"
        >
          {/* Out-of-Focus Camera Depth Scrim */}
          <DagScrim onClose={onClose} reduceMotion={!!reduceMotion} />

          {/* Full-screen on mobile, 70% Right Slide-Over Rounded Waterfall Pane on md+ */}
          <motion.aside
            role="dialog"
            aria-modal="true"
            aria-label="Execution DAG waterfall"
            initial={reduceMotion ? { opacity: 0 } : { x: "100%" }}
            animate={
              reduceMotion
                ? { opacity: 1, transition: { duration: 0.12 } }
                : { x: 0, transition: { duration: 0.28, ease: DRAWER_EASE } }
            }
            exit={
              reduceMotion
                ? { opacity: 0, pointerEvents: "none", transition: { opacity: { duration: 0.1 }, pointerEvents: { duration: 0 } } }
                : {
                    x: "100%",
                    pointerEvents: "none",
                    transition: {
                      x: { duration: 0.2, ease: DRAWER_EASE },
                      pointerEvents: { duration: 0 },
                    },
                  }
            }
            className="relative z-10 flex h-[100dvh] w-full flex-col overflow-hidden border-[#242834] bg-[#131418] md:my-3 md:mr-3 md:h-[calc(100dvh-1.5rem)] md:w-[70vw] md:min-w-[680px] md:max-w-[1120px] md:rounded-[20px] md:border"
          >
            {/* Pane Header */}
            <div className="flex shrink-0 items-center justify-between gap-3 border-b border-[#1f222a] pb-3 pl-[max(1rem,env(safe-area-inset-left,0px))] pr-[max(0.75rem,env(safe-area-inset-right,0px))] pt-[max(0.75rem,env(safe-area-inset-top,0px))] md:px-5 md:py-3">
              <div className="flex min-w-0 items-center gap-2.5">
                <GitBranch size={16} className="shrink-0 text-[#828794]" />
                <h2 className="shrink-0 text-[14.5px] font-semibold tracking-[-0.01em] text-[#f5f6f8]">
                  Execution DAG
                </h2>
                <span className="hidden text-[#5a5e68] sm:inline">·</span>
                <p className="hidden truncate text-[13px] text-[#a6aab4] sm:block">{trace.query}</p>
              </div>

              <div className="flex shrink-0 items-center gap-3">
                <div className="font-mono-tabular hidden items-center gap-2 text-[12px] text-[#828794] lg:flex">
                  <span className={trace.blocked ? "text-[#ff5555]" : "text-[#f5f6f8]"}>
                    {(trace.wall_ms / 1000).toFixed(2)}s
                  </span>
                  <span>·</span>
                  <span className="font-sans text-[#d2d6df]">{planLabel}</span>
                  <span>·</span>
                  <span>{statusLabel}</span>
                  <span>·</span>
                  <span>${trace.cost.total_equiv_usd.toFixed(5)}</span>
                </div>

                <button
                  type="button"
                  onClick={onClose}
                  aria-label="Close Execution DAG"
                  className="flex h-11 w-11 shrink-0 select-none touch-manipulation items-center justify-center rounded-[10px] text-[#a6aab4] transition-[color,background-color,transform] duration-100 ease-out hover:bg-white/[0.06] hover:text-[#f5f6f8] active:scale-[0.94] active:bg-white/[0.1] active:text-[#f5f6f8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] md:h-9 md:w-9 md:rounded-[8px]"
                >
                  <X size={18} className="md:h-[16px] md:w-[16px]" />
                </button>
              </div>
            </div>

            {/* Body */}
            <div
              key={trace.trace_id}
              className="min-h-0 flex-1 space-y-4 overflow-y-auto overscroll-contain pb-[max(1.25rem,env(safe-area-inset-bottom,0px))] pl-[max(1rem,env(safe-area-inset-left,0px))] pr-[max(1rem,env(safe-area-inset-right,0px))] pt-4 md:px-5 md:py-4"
            >
              {/* Plain-English Run Summary */}
              <div
                className={cn(
                  "rounded-[12px] border px-4 py-3",
                  trace.blocked
                    ? "border-[#ff5555]/35 bg-[#2e1214]/45"
                    : "border-[#22252e] bg-[#17191f]"
                )}
              >
                <div className="min-w-0">
                  <p className="mb-1 line-clamp-2 break-words text-[13px] font-medium text-[#f5f6f8] sm:hidden">
                    {trace.query}
                  </p>
                  <p className={cn("break-words text-[13.5px] font-semibold", trace.blocked ? "text-[#ff5555]" : "text-[#f5f6f8]")}>
                    {timeline.headline}
                  </p>
                  <p className="mt-1 break-words text-[12.5px] leading-relaxed text-[#b4b8c2]">
                    {timeline.narrative}
                  </p>
                </div>

                {/* Summary metrics shown below lg so mobile/tablet never lose telemetry */}
                <div className="font-mono-tabular mt-2.5 flex flex-wrap items-center gap-x-2.5 gap-y-1 border-t border-white/[0.07] pt-2.5 text-[11.5px] text-[#a6aab4] lg:hidden">
                  <span className={trace.blocked ? "font-medium text-[#ff5555]" : "font-medium text-[#f5f6f8]"}>
                    {(trace.wall_ms / 1000).toFixed(2)}s
                  </span>
                  <span aria-hidden="true" className="text-[#5a5e68]">·</span>
                  <span className="font-sans text-[#d2d6df]">{planLabel}</span>
                  <span aria-hidden="true" className="text-[#5a5e68]">·</span>
                  <span>{statusLabel}</span>
                  <span aria-hidden="true" className="text-[#5a5e68]">·</span>
                  <span>${trace.cost.total_equiv_usd.toFixed(5)}</span>
                </div>
              </div>

              {/* Full Live-Executing Waterfall (horizontally scrollable on narrow mobile screens) */}
              <div className="space-y-1.5">
                <div className="overflow-x-auto overscroll-x-contain rounded-[12px] [touch-action:pan-x_pan-y] md:overflow-visible">
                  <div className="min-w-[540px] md:min-w-0">
                    <AgentTrace
                      key={trace.trace_id}
                      spans={timeline.spans}
                      duration={timeline.totalMs}
                      runId={timeline.runLabel}
                      model={timeline.modelSummary}
                      headerTone={trace.blocked ? "error" : "ok"}
                      selectedSpanId={activeId}
                      defaultTime={0}
                      autoPlay={true}
                      loop={false}
                      speed={0.55}
                      showRuler={true}
                      showTransport={true}
                      showTokens={true}
                      showSpeedToggle={true}
                      seekOnSelect="smart"
                      labelWidth={210}
                      rowHeight={30}
                      onSpanSelect={(span) => {
                        setSelectedSpanId(span.id);
                        setMobilePane("details");
                      }}
                    />
                  </div>
                </div>
                <p className="text-right text-[11px] text-[#828794] md:hidden">
                  Swipe timeline horizontally to inspect bars
                </p>
              </div>

              {/* Mobile Segmented Pane Switcher (< lg) */}
              <div
                role="tablist"
                aria-label="Inspector view"
                className="grid grid-cols-2 gap-1 rounded-[10px] border border-[#242834] bg-[#0f1014] p-1 lg:hidden"
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={mobilePane === "details"}
                  onClick={() => setMobilePane("details")}
                  className={cn(
                    "min-h-[44px] select-none touch-manipulation rounded-[7px] px-3 text-[12.5px] font-medium transition-[color,background-color,transform] duration-100 ease-out active:scale-[0.97] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#638cff]",
                    mobilePane === "details"
                      ? "bg-[#21242b] text-[#f5f6f8]"
                      : "text-[#828794] hover:text-[#f5f6f8]"
                  )}
                >
                  Step Details
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={mobilePane === "steps"}
                  onClick={() => setMobilePane("steps")}
                  className={cn(
                    "min-h-[44px] select-none touch-manipulation rounded-[7px] px-3 text-[12.5px] font-medium transition-[color,background-color,transform] duration-100 ease-out active:scale-[0.97] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#638cff]",
                    mobilePane === "steps"
                      ? "bg-[#21242b] text-[#f5f6f8]"
                      : "text-[#828794] hover:text-[#f5f6f8]"
                  )}
                >
                  All Steps ({stepCount})
                </button>
              </div>

              {/* 2-Column Bottom Inspector on lg+, clean tabbed panes on mobile */}
              <div className="grid gap-4 lg:grid-cols-12">
                {/* Left 7 cols: Engaging Plain-English Step Details */}
                <div className={cn("lg:col-span-7", mobilePane !== "details" && "hidden lg:block")}>
                  {activeDetail && (
                    <motion.section
                      key={activeDetail.id}
                      aria-label="Selected step details"
                      initial={reduceMotion ? false : { opacity: 0, y: 4 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ duration: 0.12, ease: STEP_EASE }}
                      className="flex h-full flex-col rounded-[12px] border border-[#242834] bg-[#16181e] p-4"
                    >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex min-w-0 items-center gap-2">
                            <span className="truncate text-[11.5px] font-medium text-[#828794]">
                              {activeDetail.stepGroup}
                            </span>
                            <span
                              className={cn(
                                "shrink-0 rounded-full border px-2 py-0.5 text-[10.5px] font-medium",
                                activeDetail.outcome === "blocked"
                                  ? "border-[#ff5555]/40 bg-[#2e1214] text-[#ff5555]"
                                  : "border-[#2a2e39] bg-[#1d2028] text-[#d2d6df]"
                              )}
                            >
                              {activeDetail.badge}
                            </span>
                          </div>

                          {stepCount > 1 && (
                            <div className="flex shrink-0 items-center gap-1.5">
                              <span className="font-mono-tabular mr-0.5 text-[11.5px] text-[#828794]">
                                {stepIndex + 1}/{stepCount}
                              </span>
                              <button
                                type="button"
                                onClick={() => goStep(-1)}
                                aria-label="Previous step"
                                className="flex h-11 w-11 select-none touch-manipulation items-center justify-center rounded-[8px] border border-[#262932] bg-[#1b1d24] text-[#a6aab4] transition-[color,background-color,border-color,transform] duration-100 ease-out hover:border-[#363b47] hover:text-[#f5f6f8] active:scale-[0.94] active:bg-[#262932] active:text-[#f5f6f8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] md:h-8 md:w-8 md:rounded-[6px]"
                              >
                                <CaretRight size={16} weight="regular" className="rotate-180 md:h-[14px] md:w-[14px]" />
                              </button>
                              <button
                                type="button"
                                onClick={() => goStep(1)}
                                aria-label="Next step"
                                className="flex h-11 w-11 select-none touch-manipulation items-center justify-center rounded-[8px] border border-[#262932] bg-[#1b1d24] text-[#a6aab4] transition-[color,background-color,border-color,transform] duration-100 ease-out hover:border-[#363b47] hover:text-[#f5f6f8] active:scale-[0.94] active:bg-[#262932] active:text-[#f5f6f8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] md:h-8 md:w-8 md:rounded-[6px]"
                              >
                                <CaretRight size={16} weight="regular" className="md:h-[14px] md:w-[14px]" />
                              </button>
                            </div>
                          )}
                        </div>

                        <div className="mt-2.5 flex items-baseline justify-between gap-3">
                          <h3 className="min-w-0 break-words text-[15px] font-semibold text-[#f5f6f8]">
                            {activeDetail.title}
                          </h3>
                          <span className="font-mono-tabular shrink-0 text-[12px] text-[#828794]">
                            {activeDetail.durationLabel}
                          </span>
                        </div>

                        <div className="mt-3 space-y-3">
                          <div>
                            <h4 className="text-[11px] font-medium tracking-wide text-[#828794]">
                              What happened
                            </h4>
                            <p className="mt-1 break-words text-[13px] leading-[1.6] text-[#e5e7ec]">
                              {activeDetail.whatHappened}
                            </p>
                          </div>

                          <div>
                            <h4 className="text-[11px] font-medium tracking-wide text-[#828794]">
                              Why KAIRO chose this
                            </h4>
                            <p className="mt-1 break-words text-[12.5px] leading-[1.6] text-[#a6aab4]">
                              {activeDetail.whyChosen}
                            </p>
                          </div>
                        </div>

                        {activeDetail.metrics.length > 0 && (
                          <dl className="mt-4 divide-y divide-[#20232c] rounded-[8px] border border-[#20232c] bg-[#101115] px-3 py-1">
                            {activeDetail.metrics.map((m) => (
                              <div key={m.label} className="flex items-baseline justify-between gap-3 py-1.5 text-[12px]">
                                <dt className="shrink-0 text-[#828794]">{m.label}</dt>
                                <dd
                                  className={cn(
                                    "font-mono-tabular min-w-0 break-words text-right",
                                    m.highlight === "bad" ? "text-[#ff5555]" : "text-[#f5f6f8]"
                                  )}
                                >
                                  {m.value}
                                </dd>
                              </div>
                            ))}
                          </dl>
                        )}
                    </motion.section>
                  )}
                </div>

                {/* Right 5 cols: Hierarchical All Steps Tree */}
                <div className={cn("lg:col-span-5", mobilePane !== "steps" && "hidden lg:block")}>
                  <div className="flex h-full flex-col rounded-[12px] border border-[#22252e] bg-[#16181e] p-3.5">
                    <div className="mb-2.5 flex items-center justify-between px-1">
                      <span className="text-[12.5px] font-medium text-[#d2d6df]">
                        All steps ({stepCount})
                      </span>
                      <span className="text-[11px] text-[#828794]">
                        <span className="lg:hidden">Tap</span>
                        <span className="hidden lg:inline">Click</span> to inspect
                      </span>
                    </div>
                    <ol className="flex-1 space-y-1 overflow-y-auto overscroll-contain pr-1 lg:space-y-0.5">
                      {timeline.orderedSteps.map((node) => {
                        const step = timeline.detailsById[node.id];
                        if (!step) return null;
                        const isSelected = node.id === activeId;
                        const isChild = node.depth > 0;
                        return (
                          <li key={node.id} className={isChild ? "relative" : "pt-0.5 first:pt-0"}>
                            {isChild && (
                              <>
                                <span
                                  aria-hidden="true"
                                  className="pointer-events-none absolute bottom-0 left-3.5 top-0 w-px bg-[#262a34]"
                                />
                                <span
                                  aria-hidden="true"
                                  className="pointer-events-none absolute left-3.5 top-1/2 h-px w-2 bg-[#262a34]"
                                />
                              </>
                            )}
                            <button
                              type="button"
                              onClick={() => {
                                setSelectedSpanId(node.id);
                                setMobilePane("details");
                              }}
                              className={cn(
                                "flex min-h-[44px] w-full cursor-pointer select-none touch-manipulation items-center justify-between gap-2 rounded-[7px] py-2.5 text-left transition-[color,background-color,transform] duration-100 ease-out active:scale-[0.985] active:bg-white/[0.08] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#638cff] lg:min-h-0 lg:py-1.5",
                                isChild ? "pl-7 pr-2.5 text-[12.5px] lg:text-[12px]" : "px-2.5 text-[13px] lg:text-[12.5px]",
                                isSelected
                                  ? "bg-[#1e2330] text-white"
                                  : isChild
                                    ? "text-[#a6aab4] hover:bg-white/[0.03] hover:text-[#f5f6f8]"
                                    : "text-[#e5e7ec] hover:bg-white/[0.035] hover:text-white"
                              )}
                            >
                              <span
                                className={cn(
                                  "min-w-0 truncate",
                                  isChild ? "font-normal" : "font-medium",
                                  step.outcome === "blocked" && "text-[#ff5555]"
                                )}
                              >
                                {step.title}
                              </span>
                              <span className="font-mono-tabular shrink-0 text-[11px] text-[#828794]">
                                {step.durationLabel}
                              </span>
                            </button>
                          </li>
                        );
                      })}
                    </ol>
                  </div>
                </div>
              </div>
            </div>
          </motion.aside>
        </motion.div>
      )}
    </AnimatePresence>
  );

  if (typeof document === "undefined") return null;
  return createPortal(overlay, document.body);
}
