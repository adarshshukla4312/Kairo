import { useEffect } from "react";
import { X } from "@phosphor-icons/react";
import { getPlanLabel } from "../../lib/dagMapper";
import type { TelemetryTrace } from "../../types/kairo";

interface TraceDrawerProps {
  open: boolean;
  sessionTraces: TelemetryTrace[];
  onClose: () => void;
  onSelectTrace: (trace: TelemetryTrace) => void;
}

export function TraceDrawer({ open, sessionTraces, onClose, onSelectTrace }: TraceDrawerProps) {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end overscroll-contain bg-black/65"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Session History"
        onClick={(e) => e.stopPropagation()}
        className="flex h-[100dvh] w-[min(420px,100vw)] flex-col border-l border-[#262932] bg-[#141518] pb-[max(1rem,env(safe-area-inset-bottom,0px))] pl-[max(1rem,env(safe-area-inset-left,0px))] pr-[max(1rem,env(safe-area-inset-right,0px))] pt-[max(1rem,env(safe-area-inset-top,0px))] shadow-2xl"
      >
        <div className="flex shrink-0 items-center justify-between gap-3 border-b border-[#22252e] pb-3">
          <div className="min-w-0">
            <h2 className="text-[14px] font-medium text-[#f5f6f8]">Session History</h2>
            <p className="mt-0.5 text-[11.5px] text-[#828794]">
              Queries from your current session
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close history"
            className="-mr-1.5 flex h-11 w-11 shrink-0 select-none touch-manipulation items-center justify-center rounded-[10px] text-[#a6aab4] transition-[color,background-color,transform] duration-100 ease-out hover:bg-[#21242b] hover:text-[#f5f6f8] active:scale-[0.94] active:bg-[#2b2f38] active:text-[#f5f6f8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff]"
          >
            <X size={18} />
          </button>
        </div>

        <div className="mt-3 flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto overscroll-contain">
          {sessionTraces.length === 0 ? (
            <p className="pt-2 text-[13px] text-[#828794]">
              No queries in this session yet.
            </p>
          ) : (
            sessionTraces.map((item) => (
              <button
                key={item.trace_id}
                type="button"
                onClick={() => {
                  onSelectTrace(item);
                  onClose();
                }}
                className="flex min-h-[44px] w-full select-none touch-manipulation flex-col rounded-[8px] border border-[#22252e] bg-[#181a1f] p-3 text-left transition-[border-color,background-color,transform] duration-100 ease-out hover:border-[#638cff] active:scale-[0.985] active:border-[#638cff] active:bg-[#21242b] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#638cff]"
              >
                <div className="flex w-full items-center justify-between gap-2">
                  <span className="truncate text-[11.5px] font-medium text-[#638cff]">
                    {getPlanLabel(item.plan)}
                  </span>
                  <span className="font-mono-tabular shrink-0 text-[11px] text-[#33d17a]">
                    {(item.wall_ms / 1000).toFixed(2)}s
                  </span>
                </div>
                <span className="mt-1 line-clamp-2 min-w-0 break-words text-[13px] text-[#f5f6f8]">
                  {item.query}
                </span>
                <span className="mt-1 text-[11px] text-[#828794]">
                  {item.blocked
                    ? "Blocked by Security Shield"
                    : `${Math.round(item.confidence.calibrated * 100)}% reliability`}
                </span>
              </button>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
