import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { CaretDown, ListChecks, X } from "@phosphor-icons/react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { TEST_QUERY_PRESETS, type PromptSuggestionItem, type PromptTier } from "./ConversationStream";

interface QueryExamplesRailProps {
  activeTier?: PromptTier | null;
  collapsed?: boolean;
  disabled?: boolean;
  onToggleCollapse?: () => void;
  onSelectPreset: (item: PromptSuggestionItem) => void;
}

/**
 * Floating compact monochrome/cobalt sticky card shown on the left during active chat on desktop,
 * plus an accessible mobile trigger pill opening a portaled bottom sheet on < lg viewports.
 */
export function QueryExamplesRail({
  activeTier = null,
  collapsed = false,
  disabled = false,
  onToggleCollapse,
  onSelectPreset,
}: QueryExamplesRailProps) {
  const [sheetOpen, setSheetOpen] = useState(false);
  const reduceMotion = useReducedMotion();

  useEffect(() => {
    if (!sheetOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSheetOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [sheetOpen]);

  const handleMobileSelect = (item: PromptSuggestionItem) => {
    onSelectPreset(item);
    setSheetOpen(false);
  };

  const mobileSheet =
    typeof document !== "undefined"
      ? createPortal(
          <AnimatePresence>
            {sheetOpen && (
              <div className="fixed inset-0 z-[60] flex items-end lg:hidden">
                <motion.div
                  aria-hidden="true"
                  initial={reduceMotion ? false : { opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={reduceMotion ? undefined : { opacity: 0 }}
                  transition={{ duration: 0.16 }}
                  onClick={() => setSheetOpen(false)}
                  className="fixed inset-0 bg-black/65 backdrop-blur-[4px]"
                />
                <motion.div
                  role="dialog"
                  aria-modal="true"
                  aria-label="Test Queries"
                  initial={reduceMotion ? false : { y: "100%" }}
                  animate={{ y: 0 }}
                  exit={reduceMotion ? undefined : { y: "100%" }}
                  transition={{ duration: 0.22, ease: [0.16, 1, 0.3, 1] }}
                  className="relative z-10 flex max-h-[82dvh] w-full flex-col overflow-hidden rounded-t-[20px] border-x border-t border-[#262932] bg-[#141518] pb-[env(safe-area-inset-bottom,0px)] pl-[env(safe-area-inset-left,0px)] pr-[env(safe-area-inset-right,0px)]"
                >
                  <div className="flex shrink-0 justify-center pt-2.5" aria-hidden="true">
                    <span className="h-1 w-9 rounded-full bg-white/20" />
                  </div>

                  <div className="flex shrink-0 items-center justify-between gap-3 border-b border-[#22252e] px-4 pb-3 pt-2">
                    <div className="min-w-0">
                      <h2 className="font-mono-tabular text-[12px] font-semibold uppercase tracking-[0.14em] text-[#f5f6f8]">
                        Test Queries
                      </h2>
                      <p className="mt-0.5 text-[12px] text-[#828794]">
                        Tap a scenario to run it through KAIRO
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => setSheetOpen(false)}
                      aria-label="Close test queries"
                      className="-mr-1.5 flex h-11 w-11 shrink-0 select-none touch-manipulation items-center justify-center rounded-[10px] text-[#a6aab4] transition-[color,background-color,transform] duration-100 ease-out hover:bg-white/[0.06] hover:text-[#f5f6f8] active:scale-[0.94] active:bg-white/[0.1] active:text-[#f5f6f8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff]"
                    >
                      <X size={18} />
                    </button>
                  </div>

                  <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-3 py-3">
                    <div className="flex flex-col gap-1.5">
                      {TEST_QUERY_PRESETS.map((item, idx) => {
                        const num = String(idx + 1).padStart(2, "0");
                        const isActive = activeTier === item.tier;
                        return (
                          <button
                            key={item.tier}
                            type="button"
                            disabled={disabled}
                            onClick={() => handleMobileSelect(item)}
                            className={`group flex min-h-[52px] w-full select-none touch-manipulation flex-col justify-center rounded-[10px] border px-3.5 py-2.5 text-left transition-[color,background-color,border-color,transform] duration-100 ease-out active:scale-[0.985] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#638cff] disabled:cursor-not-allowed disabled:opacity-50 ${
                              isActive
                                ? "border-[#638cff]/70 bg-[#4f86f7] text-[#090a0e]"
                                : "border-[#22252e] bg-[#181a1f] text-[#d2d6df] hover:border-[#363b47] hover:bg-[#21242b] active:bg-[#21242b]"
                            }`}
                          >
                            <div className="font-mono-tabular flex items-center gap-2.5 text-[12.5px] font-semibold tracking-[0.06em]">
                              <span className={isActive ? "text-[#090a0e]" : "text-[#828794]"}>
                                {num}
                              </span>
                              <span className="uppercase">{item.tier}</span>
                            </div>
                            <span
                              className={`font-mono-tabular mt-0.5 pl-[26px] text-[11px] leading-snug ${
                                isActive ? "font-medium text-[#090a0e]/85" : "text-[#828794]"
                              }`}
                            >
                              {item.pipeline}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </motion.div>
              </div>
            )}
          </AnimatePresence>,
          document.body
        )
      : null;

  const mobileTrigger = (
    <div className="absolute left-[max(0.75rem,env(safe-area-inset-left,0px))] top-2.5 z-30 lg:hidden">
      <button
        type="button"
        aria-haspopup="dialog"
        aria-expanded={sheetOpen}
        onClick={() => setSheetOpen(true)}
        className="font-mono-tabular inline-flex min-h-[44px] select-none touch-manipulation items-center gap-2 rounded-full border border-white/25 bg-[#0b0c0f]/92 px-3.5 text-[11.5px] font-semibold uppercase tracking-[0.1em] text-[#e5e7ec] backdrop-blur-md transition-[color,background-color,border-color,transform] duration-100 ease-out hover:border-white/45 hover:text-[#f5f6f8] active:scale-[0.96] active:bg-[#1c1e24] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff]"
      >
        <ListChecks size={15} weight="regular" aria-hidden="true" className="shrink-0 text-[#a6aab4]" />
        <span>Test Queries</span>
        {activeTier && (
          <span
            aria-hidden="true"
            className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#638cff]"
          />
        )}
      </button>
    </div>
  );

  if (collapsed) {
    return (
      <>
        {mobileTrigger}
        {mobileSheet}
        <aside aria-label="Show test queries sidebar" className="hidden shrink-0 pl-5 pt-6 lg:block">
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-expanded={false}
            title="Show Test Queries sidebar"
            className="font-mono-tabular sticky top-6 inline-flex min-h-[36px] select-none touch-manipulation items-center gap-2 rounded-[8px] border border-white/45 bg-[#0b0c0f]/95 px-3 py-2 text-[11px] font-semibold uppercase tracking-[0.12em] text-[#d2d6df] transition-[color,border-color,transform] duration-100 ease-out hover:border-white/80 hover:text-[#f5f6f8] active:scale-[0.97] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff]"
          >
            <span>Test Queries</span>
            <CaretDown size={12} aria-hidden="true" className="-rotate-90 text-[#8a8f9c]" />
          </button>
        </aside>
      </>
    );
  }

  return (
    <>
      {mobileTrigger}
      {mobileSheet}
      <aside aria-label="Test these types of queries" className="hidden shrink-0 pl-5 pt-6 lg:block">
        <div className="sticky top-6 max-h-[calc(100dvh-96px)] w-[248px] overflow-y-auto overscroll-contain rounded-[10px] border-[1.5px] border-white/80 bg-[#0b0c0f]/95 p-3.5 backdrop-blur-sm">
          <div className="flex items-center justify-between gap-2 px-2">
            <p className="font-mono-tabular text-[11px] font-semibold uppercase tracking-[0.16em] text-[#8a8f9c]">
              Test Queries
            </p>
            {onToggleCollapse && (
              <button
                type="button"
                onClick={onToggleCollapse}
                aria-expanded={true}
                aria-label="Hide sidebar"
                title="Hide sidebar"
                className="font-mono-tabular inline-flex select-none touch-manipulation items-center gap-1 rounded-[5px] px-1.5 py-0.5 text-[10.5px] font-medium uppercase tracking-[0.08em] text-[#8a8f9c] transition-[color,background-color,transform] duration-100 ease-out hover:bg-white/[0.07] hover:text-[#f5f6f8] active:scale-[0.95] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff]"
              >
                <CaretDown size={11} aria-hidden="true" className="rotate-90" />
                <span>Hide</span>
              </button>
            )}
          </div>

          <div className="mt-2.5 flex flex-col gap-1">
            {TEST_QUERY_PRESETS.map((item, idx) => {
              const num = String(idx + 1).padStart(2, "0");
              const isActive = activeTier === item.tier;
              return (
                <button
                  key={item.tier}
                  type="button"
                  disabled={disabled}
                  onClick={() => onSelectPreset(item)}
                  className={`group flex w-full select-none touch-manipulation flex-col rounded-[6px] px-2.5 py-1.5 text-left transition-[color,background-color,transform] duration-100 ease-out active:scale-[0.98] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] disabled:cursor-not-allowed disabled:opacity-50 ${
                    isActive
                      ? "bg-[#4f86f7] text-[#090a0e]"
                      : "text-[#9ca3af] hover:bg-white/[0.06] hover:text-[#f5f6f8] active:bg-white/[0.09]"
                  }`}
                >
                  <div className="font-mono-tabular flex items-center gap-2.5 text-[12px] font-semibold tracking-[0.06em]">
                    <span className={isActive ? "text-[#090a0e]" : "text-[#6b7280] group-hover:text-[#a6aab4]"}>
                      {num}
                    </span>
                    <span className="uppercase">{item.tier}</span>
                  </div>
                  <span
                    className={`font-mono-tabular mt-0.5 pl-[24px] text-[10px] leading-snug ${
                      isActive ? "font-medium text-[#090a0e]/85" : "text-[#6b7280] group-hover:text-[#a6aab4]"
                    }`}
                  >
                    {item.pipeline}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </aside>
    </>
  );
}
