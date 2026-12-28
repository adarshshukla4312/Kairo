import { Component, type ErrorInfo, type ReactNode, useCallback, useRef, useState } from "react";
import { ArrowUp } from "@phosphor-icons/react";
import { streamInfer, uploadMedia } from "./api/client";
import { logClientEvent } from "./lib/logger";
import { BenchmarksView } from "./components/control-room/BenchmarksView";
import { CompareView } from "./components/control-room/CompareView";
import {
  ConversationStream,
  PROMPT_SUGGESTIONS,
  type ChatTurn,
  type PromptSuggestionItem,
  type PromptTier,
} from "./components/control-room/ConversationStream";
import { ExecutionDagSidebar } from "./components/control-room/ExecutionDagSidebar";
import { QueryExamplesRail } from "./components/control-room/QueryExamplesRail";
import { TopControlBar, type ControlRoomTab } from "./components/control-room/TopControlBar";
import { TraceDrawer } from "./components/control-room/TraceDrawer";
import {
  KairoChatDock,
  type KairoChatDockHandle,
  type KairoSubmitPayload,
} from "./components/kairo/KairoChatDock";
import { KairoOrb } from "./components/kairo/KairoOrb";
import { GrainBackdrop } from "./components/ui/GrainBackdrop";
import type { ConversationMessage, TelemetryTrace } from "./types/kairo";

class ErrorBoundary extends Component<{ children: ReactNode }, { hasError: boolean; message: string }> {
  state = { hasError: false, message: "" };
  static getDerivedStateFromError(err: Error) {
    return { hasError: true, message: err.message };
  }
  componentDidCatch(error: Error, info: ErrorInfo) {
    logClientEvent("error", "ui.error_boundary", "render_crash", {
      message: error.message,
      componentStack: info.componentStack?.slice(0, 400),
    });
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="flex min-h-[100dvh] flex-col items-center justify-center bg-[#0f0f0f] pt-[calc(1.5rem+env(safe-area-inset-top,0px))] pr-[calc(1.5rem+env(safe-area-inset-right,0px))] pb-[calc(1.5rem+env(safe-area-inset-bottom,0px))] pl-[calc(1.5rem+env(safe-area-inset-left,0px))] text-[#f5f6f8]">
          <p className="max-w-md text-center text-[15px] font-medium break-words text-[#ff5555]">
            UI Render Error: {this.state.message}
          </p>
          <button
            type="button"
            onClick={() => this.setState({ hasError: false, message: "" })}
            className="mt-4 inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-[8px] bg-[#0007cd] px-5 py-2.5 text-[13px] font-medium text-[#f5f6f8] transition-[background-color,transform] duration-150 hover:bg-[#1422e8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] active:scale-[0.97] active:bg-[#0005a3] motion-reduce:transform-none motion-reduce:transition-none"
          >
            Recover
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

const TIER_ROUTE_SHORT: Record<string, string> = {
  Easy: "Qwen 27B",
  Medium: "Firecrawl + LLM",
  Hard: "120B + Sarvam verify",
};

const MOBILE_SUGGESTION_SHORT: Partial<Record<PromptTier, string>> = {
  Easy: "Taj Mahal",
  Medium: "Python news",
  Hard: "FDA + Warfarin",
};

export default function App() {
  const [activeTab, setActiveTab] = useState<ControlRoomTab>("chat");
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [dagTrace, setDagTrace] = useState<TelemetryTrace | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [stageText, setStageText] = useState("Routing...");
  const [tracesOpen, setTracesOpen] = useState(false);
  const [voiceActive, setVoiceActive] = useState(false);
  const [activeTier, setActiveTier] = useState<PromptTier | null>(null);
  const [railCollapsed, setRailCollapsed] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const dockRef = useRef<KairoChatDockHandle | null>(null);
  const turnsRef = useRef<ChatTurn[]>([]);
  turnsRef.current = turns;

  const buildConversationContext = (hasNewUpload: boolean): {
    history: ConversationMessage[];
    recent_media_ids: string[];
  } => {
    const completed = turnsRef.current.filter(
      (t): t is ChatTurn & { trace: TelemetryTrace } =>
        Boolean(!t.pending && !t.error && t.trace && !t.trace.blocked && t.trace.answer)
    );
    const history: ConversationMessage[] = [];
    for (const turn of completed.slice(-4)) {
      const hadImages = Boolean(turn.mediaIds?.length || turn.images?.length || turn.trace.media_assets?.length);
      history.push({
        role: "user",
        content: turn.query.slice(0, 1500),
        has_images: hadImages,
      });
      history.push({
        role: "assistant",
        content: turn.trace.answer.slice(0, 1500),
      });
    }
    let recent_media_ids: string[] = [];
    if (!hasNewUpload) {
      for (let i = completed.length - 1; i >= Math.max(0, completed.length - 3); i--) {
        const t = completed[i];
        const ids =
          t.mediaIds && t.mediaIds.length > 0
            ? t.mediaIds
            : (t.trace.media_assets ?? []).map((a) => a.media_id).filter(Boolean);
        if (ids.length > 0) {
          recent_media_ids = ids.slice(0, 3);
          break;
        }
      }
    }
    return { history, recent_media_ids };
  };

  const handleSubmit = async (payload: KairoSubmitPayload) => {
    if (isRunning) return;
    const turnId = Math.random().toString(36).slice(2);
    const attachedMediaIds =
      payload.media_ids && payload.media_ids.length > 0
        ? payload.media_ids
        : payload.media_id
          ? [payload.media_id]
          : [];
    const hasNewUpload = attachedMediaIds.length > 0;
    const { history, recent_media_ids } = buildConversationContext(hasNewUpload);
    const nextTurns: ChatTurn[] = [
      ...turnsRef.current,
      {
        id: turnId,
        query: payload.query,
        images: payload.images,
        mediaIds: attachedMediaIds.length > 0 ? attachedMediaIds : undefined,
        inputMode: payload.input_mode,
        stt: payload.stt ?? null,
        pending: true,
      },
    ];
    turnsRef.current = nextTurns;
    setTurns(nextTurns);
    setStageText("Routing...");
    setIsRunning(true);

    const ctrl = new AbortController();
    abortRef.current = ctrl;
    logClientEvent("info", "ui.app", "turn_submit", {
      turn_id: turnId,
      input_mode: payload.input_mode,
      has_media: Boolean(hasNewUpload || payload.has_captured_frame),
      history_len: history.length,
      has_recent_media: recent_media_ids.length > 0,
      query_len: payload.query.length,
    });

    try {
      await streamInfer(
        {
          query: payload.query,
          input_mode: payload.input_mode,
          policy_mode: "auto",
          media_id: payload.media_id,
          media_ids: payload.media_ids,
          recent_media_ids,
          history,
          has_captured_frame: payload.has_captured_frame,
          explicit_image_upload: payload.explicit_image_upload,
          stt: payload.stt,
        },
        {
          onStage: (stage) => setStageText(stage),
          onToken: (delta) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === turnId
                  ? { ...t, streamText: (t.streamText || "") + delta, streamed: true }
                  : t
              )
            );
          },
          onFinal: (tr) => {
            logClientEvent(
              "info",
              "ui.app",
              "turn_complete",
              { turn_id: turnId, plan: tr.plan, under_sla: tr.under_sla, blocked: tr.blocked },
              { request_id: tr.request_id, trace_id: tr.trace_id, duration_ms: tr.wall_ms }
            );
            setTurns((prev) =>
              prev.map((t) => (t.id === turnId ? { ...t, trace: tr, pending: false } : t))
            );
          },
        },
        ctrl.signal
      );
    } catch (err) {
      if ((err as Error).name === "AbortError") {
        logClientEvent("info", "ui.app", "turn_aborted", { turn_id: turnId });
      } else {
        const msg = err instanceof Error ? err.message : "Inference failed";
        logClientEvent("error", "ui.app", "turn_error", { turn_id: turnId, error: msg });
        setTurns((prev) =>
          prev.map((t) => (t.id === turnId ? { ...t, pending: false, error: msg } : t))
        );
      }
    } finally {
      abortRef.current = null;
      setIsRunning(false);
    }
  };

  const handleAbort = () => {
    abortRef.current?.abort();
    setIsRunning(false);
  };

  const handleInspectDag = useCallback((tr: TelemetryTrace) => {
    setDagTrace((cur) => (cur?.trace_id === tr.trace_id ? null : tr));
  }, []);

  const handleRunPreset = async (item: PromptSuggestionItem) => {
    if (isRunning) return;
    setActiveTier(item.tier);
    if (!item.sampleImageUrl) {
      void handleSubmit({ query: item.query, input_mode: "text" });
      return;
    }
    try {
      const resp = await fetch(item.sampleImageUrl);
      if (!resp.ok) throw new Error("Failed to load sample image");
      const blob = await resp.blob();
      const uploaded = await uploadMedia(blob, item.sampleImageName || "vision-sample.jpg");
      void handleSubmit({
        query: item.query,
        input_mode: "text",
        media_id: uploaded.media_id,
        media_ids: [uploaded.media_id],
        has_captured_frame: true,
        explicit_image_upload: true,
        images: [
          {
            previewUrl: item.sampleImageUrl,
            kb: uploaded.raw_kb,
            label: item.sampleImageName || "Sample image",
          },
        ],
      });
    } catch {
      void handleSubmit({ query: item.query, input_mode: "text" });
    }
  };

  const isEmpty = turns.length === 0;
  const sessionTraces: TelemetryTrace[] = turns
    .map((t) => t.trace)
    .filter((tr): tr is TelemetryTrace => Boolean(tr))
    .reverse();

  const bgDimClass = voiceActive
    ? "pointer-events-none select-none blur-[5px] opacity-35 transition-opacity duration-200 ease-[cubic-bezier(0.23,1,0.32,1)] motion-reduce:transition-none"
    : "transition-opacity duration-200 ease-[cubic-bezier(0.23,1,0.32,1)] motion-reduce:transition-none";

  const dagBackdropBlurClass = dagTrace
    ? "pointer-events-none select-none opacity-65 transition-opacity duration-200 ease-[cubic-bezier(0.23,1,0.32,1)] motion-reduce:transition-none"
    : "transition-opacity duration-200 ease-[cubic-bezier(0.23,1,0.32,1)] motion-reduce:transition-none";

  return (
    <ErrorBoundary>
      <div className="relative flex h-[100dvh] flex-col overflow-hidden bg-[#0f0f0f] text-[#f5f6f8]">
        <div className={`relative flex min-h-0 flex-1 flex-col ${dagBackdropBlurClass}`}>
          <GrainBackdrop variant={activeTab === "chat" && isEmpty ? "home" : "workspace"} />

          <div className={`relative z-10 ${bgDimClass}`}>
          <TopControlBar
            activeTab={activeTab}
            onTabChange={(tab) => {
              setActiveTab(tab);
              setDagTrace(null);
            }}
            onOpenTraces={() => setTracesOpen(true)}
          />
        </div>

        {activeTab === "chat" && (
          <main className="relative z-10 flex min-h-0 flex-1 overflow-hidden">
            {/* Floating Left Test-Queries Card: ONLY in active chat, hidden on home page */}
            {!isEmpty && (
              <div className={`flex shrink-0 ${bgDimClass}`}>
                <QueryExamplesRail
                  activeTier={activeTier}
                  collapsed={railCollapsed}
                  disabled={isRunning}
                  onToggleCollapse={() => setRailCollapsed((c) => !c)}
                  onSelectPreset={(item) => void handleRunPreset(item)}
                />
              </div>
            )}

            {isEmpty ? (
              /* Centered Composer-First Welcome with Enlarged Wobbly Kairo Hero */
              <div className="flex min-w-0 flex-1 flex-col items-center overflow-y-auto overscroll-y-contain pt-4 pr-[calc(1rem+env(safe-area-inset-right,0px))] pb-[calc(1.5rem+env(safe-area-inset-bottom,0px))] pl-[calc(1rem+env(safe-area-inset-left,0px))] sm:pb-[calc(2.5rem+env(safe-area-inset-bottom,0px))]">
                {/* my-auto centers vertically when spare height exists and prevents top clipping on short/landscape viewports */}
                <div className="my-auto flex w-full max-w-[540px] flex-col items-center">
                  {/* Full-size enlarged & wobbly Kairo centered above tagline & search box */}
                  <div
                    className={`mb-3 flex items-center justify-center transition-[opacity,transform] duration-200 ease-[cubic-bezier(0.23,1,0.32,1)] motion-reduce:transform-none motion-reduce:transition-none sm:mb-4 ${
                      voiceActive ? "pointer-events-none scale-90 opacity-0" : "opacity-100"
                    }`}
                  >
                    <KairoOrb
                      mode="hero-home"
                      positioning="inline"
                      onClick={() => dockRef.current?.expandComposer()}
                      onHoldStart={() => dockRef.current?.startVoice()}
                      onHoldEnd={() => dockRef.current?.stopVoice(true)}
                    />
                  </div>

                  <h1
                    className={`mb-4 text-center text-[24px] leading-[1.2] font-medium tracking-[-0.03em] text-[#f5f6f8] sm:mb-6 sm:text-[28px] ${bgDimClass}`}
                  >
                    What can Kairo figure out?
                  </h1>

                  <div className="mb-2 w-full">
                    <KairoChatDock
                      ref={dockRef}
                      isRunning={isRunning}
                      stageText={stageText}
                      hideRestingOrb={true}
                      onVoiceActiveChange={setVoiceActive}
                      onAbort={handleAbort}
                      onSubmit={(p) => void handleSubmit(p)}
                    />
                  </div>

                  {/* Compact pill strip on mobile so home stays spacious and centered on Kairo + composer */}
                  <div
                    className={`mt-4 flex w-full flex-wrap items-center justify-center gap-2 sm:hidden ${bgDimClass}`}
                  >
                    {PROMPT_SUGGESTIONS.map((item) => (
                      <button
                        key={item.tier}
                        type="button"
                        disabled={isRunning}
                        aria-label={`${item.tier}: ${item.query}`}
                        onClick={() => {
                          setActiveTier(item.tier);
                          void handleSubmit({ query: item.query, input_mode: "text" });
                        }}
                        className="relative inline-flex min-h-[36px] touch-manipulation select-none items-center gap-1.5 rounded-full border border-white/[0.09] bg-white/[0.03] px-3 py-1.5 text-[12px] text-[#d6d9e0] transition-[background-color,transform] duration-150 ease-[cubic-bezier(0.23,1,0.32,1)] before:absolute before:-inset-y-1 before:inset-x-0 before:content-[''] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] active:scale-[0.97] active:bg-white/[0.08] disabled:cursor-not-allowed disabled:opacity-45 motion-reduce:transform-none motion-reduce:transition-none"
                      >
                        <span className="font-medium text-[#638cff]">{item.tier}</span>
                        <span aria-hidden="true" className="text-[#5a5e68]">
                          ·
                        </span>
                        <span className="whitespace-nowrap">
                          {MOBILE_SUGGESTION_SHORT[item.tier] ?? item.tier}
                        </span>
                      </button>
                    ))}
                  </div>

                  {/* Hairline-divided 3-row interactive prompt list aligned to composer width */}
                  <div
                    className={`mt-7 hidden w-full divide-y divide-white/[0.07] border-y border-white/[0.07] sm:block ${bgDimClass}`}
                  >
                    {PROMPT_SUGGESTIONS.map((item) => (
                      <button
                        key={item.tier}
                        type="button"
                        disabled={isRunning}
                        onClick={() => {
                          setActiveTier(item.tier);
                          void handleSubmit({ query: item.query, input_mode: "text" });
                        }}
                        className="group flex min-h-[44px] w-full items-center justify-between gap-3 px-2 py-3 text-left transition-[background-color,transform] duration-150 hover:bg-white/[0.03] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#638cff] active:scale-[0.99] active:bg-white/[0.06] disabled:cursor-not-allowed disabled:opacity-45 motion-reduce:transform-none motion-reduce:transition-none sm:gap-4"
                      >
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-col gap-0.5 sm:flex-row sm:items-baseline sm:gap-2.5">
                            <span className="shrink-0 text-[11px] font-medium text-[#828794] transition-colors duration-150 group-hover:text-[#638cff] group-active:text-[#638cff] sm:w-[52px] sm:text-[11.5px]">
                              {item.tier}
                            </span>
                            <span className="line-clamp-2 text-[13.5px] leading-snug text-[#d6d9e0] transition-colors duration-150 group-hover:text-[#f5f6f8] group-active:text-[#f5f6f8] sm:truncate sm:leading-normal">
                              {item.query}
                            </span>
                          </div>
                        </div>

                        <div className="flex shrink-0 items-center gap-2.5">
                          <span className="font-mono-tabular hidden text-[11px] text-[#828794] transition-colors duration-150 group-hover:text-[#a6aab4] sm:inline">
                            {TIER_ROUTE_SHORT[item.tier]}
                          </span>
                          <ArrowUp
                            size={13}
                            className="rotate-45 text-[#828794] transition-[transform,color] duration-150 ease-[cubic-bezier(0.23,1,0.32,1)] group-hover:translate-x-[1px] group-hover:-translate-y-[1px] group-hover:text-[#f5f6f8] group-active:text-[#f5f6f8] motion-reduce:transform-none motion-reduce:transition-none"
                          />
                        </div>
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              /* Active Editorial Conversation Stream + Floating Dock with Feathered Fade */
              <div className="relative flex min-h-0 min-w-0 flex-1 flex-col">
                <div className={`flex min-h-0 flex-1 flex-col pr-[calc(1rem+env(safe-area-inset-right,0px))] pl-[calc(1rem+env(safe-area-inset-left,0px))] ${bgDimClass}`}>
                  <ConversationStream
                    turns={turns}
                    selectedTraceId={dagTrace?.trace_id ?? null}
                    onInspectDag={handleInspectDag}
                  />
                </div>

                <div className="pointer-events-none absolute inset-x-0 bottom-0 z-20 bg-gradient-to-t from-[#0f0f0f] via-[#0f0f0f]/80 to-transparent pt-14 pr-[calc(1rem+env(safe-area-inset-right,0px))] pb-[calc(1.25rem+env(safe-area-inset-bottom,0px))] pl-[calc(1rem+env(safe-area-inset-left,0px))] sm:pt-20 sm:pb-[calc(1.5rem+env(safe-area-inset-bottom,0px))]">
                  <KairoChatDock
                    ref={dockRef}
                    isRunning={isRunning}
                    stageText={stageText}
                    hideRestingOrb={false}
                    onVoiceActiveChange={setVoiceActive}
                    onAbort={handleAbort}
                    onSubmit={(p) => void handleSubmit(p)}
                  />
                </div>
              </div>
            )}

          </main>
        )}

        {activeTab === "compare" && (
          <main className="relative z-10 flex min-h-0 flex-1 overflow-hidden">
            <div className="min-h-0 min-w-0 flex-1 overflow-y-auto overscroll-y-contain pr-[env(safe-area-inset-right,0px)] pl-[env(safe-area-inset-left,0px)]">
              <CompareView
                policyMode="auto"
                selectedTraceId={dagTrace?.trace_id ?? null}
                onInspectDag={handleInspectDag}
              />
            </div>
          </main>
        )}

        {activeTab === "benchmarks" && (
          <main className="relative z-10 min-h-0 flex-1 overflow-y-auto overscroll-y-contain pr-[env(safe-area-inset-right,0px)] pl-[env(safe-area-inset-left,0px)]">
            <BenchmarksView />
          </main>
        )}
        </div>

        <ExecutionDagSidebar trace={dagTrace} onClose={() => setDagTrace(null)} />

        <TraceDrawer
          open={tracesOpen}
          sessionTraces={sessionTraces}
          onClose={() => setTracesOpen(false)}
          onSelectTrace={(tr) => {
            setDagTrace(tr);
            setActiveTab("chat");
          }}
        />
      </div>
    </ErrorBoundary>
  );
}
