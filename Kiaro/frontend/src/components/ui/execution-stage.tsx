import * as React from "react";
import * as CollapsiblePrimitive from "@radix-ui/react-collapsible";
import { CaretDown } from "@phosphor-icons/react";
import { cn } from "../../lib/utils";

export type StageOutcome =
  | "passed"
  | "blocked"
  | "skipped"
  | "warning"
  | "running"
  | "info";

interface ExecutionStageContextValue {
  title: string;
  verdict: string;
  outcome: StageOutcome;
  durationMs?: number;
  isOpen: boolean;
}

const ExecutionStageContext = React.createContext<ExecutionStageContextValue | null>(null);

function useExecutionStageContext() {
  const ctx = React.useContext(ExecutionStageContext);
  if (!ctx) {
    throw new Error("ExecutionStage subcomponents must be used inside <ExecutionStage>");
  }
  return ctx;
}

interface ExecutionStageProps {
  title: string;
  verdict: string;
  outcome: StageOutcome;
  durationMs?: number;
  defaultOpen?: boolean;
  children?: React.ReactNode;
  className?: string;
}

export function ExecutionStage({
  title,
  verdict,
  outcome,
  durationMs,
  defaultOpen = false,
  children,
  className,
}: ExecutionStageProps) {
  const [isOpen, setIsOpen] = React.useState(defaultOpen);

  const value = React.useMemo(
    () => ({ title, verdict, outcome, durationMs, isOpen }),
    [title, verdict, outcome, durationMs, isOpen]
  );

  return (
    <ExecutionStageContext.Provider value={value}>
      <CollapsiblePrimitive.Root
        data-slot="execution-stage"
        open={isOpen}
        onOpenChange={setIsOpen}
        className={cn("text-[#f5f6f8]", className)}
      >
        {children}
      </CollapsiblePrimitive.Root>
    </ExecutionStageContext.Provider>
  );
}

export function ExecutionStageHeader({
  hasDetails = true,
  className,
}: {
  hasDetails?: boolean;
  className?: string;
}) {
  const { title, verdict, outcome, durationMs, isOpen } = useExecutionStageContext();

  const dotColor: Record<StageOutcome, string> = {
    passed: "bg-[#33d17a]",
    blocked: "bg-[#ff5555]",
    warning: "bg-[#f5a524]",
    skipped: "border border-[#525661] bg-transparent",
    running: "bg-[#38bdf8] animate-pulse",
    info: "bg-[#38bdf8]",
  };

  const verdictColor: Record<StageOutcome, string> = {
    passed: "text-[#33d17a]",
    blocked: "text-[#ff5555]",
    warning: "text-[#f5a524]",
    skipped: "text-[#828794]",
    running: "text-[#38bdf8]",
    info: "text-[#38bdf8]",
  };

  return (
    <CollapsiblePrimitive.Trigger
      disabled={!hasDetails}
      className={cn(
        "group flex min-h-[44px] w-full items-start gap-3 rounded-[6px] px-2 py-2.5 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#638cff] [@media(pointer:fine)]:min-h-0 [@media(pointer:fine)]:py-2",
        hasDetails
          ? "cursor-pointer select-none hover:bg-white/[0.035] active:bg-white/[0.06]"
          : "cursor-default",
        className
      )}
    >
      <span
        aria-hidden="true"
        className={cn("mt-[6px] h-[7px] w-[7px] shrink-0 rounded-full", dotColor[outcome])}
      />

      <div className="min-w-0 flex-1">
        <div className="flex items-baseline justify-between gap-3">
          <span className="min-w-0 break-words [overflow-wrap:anywhere] text-[13px] font-medium leading-snug text-[#f5f6f8]">
            {title}
          </span>
          {typeof durationMs === "number" && (
            <span className="font-mono-tabular shrink-0 text-[11px] text-[#828794]">
              {durationMs === 0 ? "0 ms" : `${durationMs.toFixed(0)} ms`}
            </span>
          )}
        </div>
        <div className={cn("mt-0.5 break-words [overflow-wrap:anywhere] text-[12px]", verdictColor[outcome])}>
          {verdict}
        </div>
      </div>

      {hasDetails && (
        <CaretDown
          size={12}
          className={cn(
            "mt-[5px] shrink-0 text-[#5a5e68] transition-transform duration-200 group-hover:text-[#a6aab4] group-active:text-[#f5f6f8]",
            isOpen && "rotate-180"
          )}
        />
      )}
    </CollapsiblePrimitive.Trigger>
  );
}

export function ExecutionStageContent({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <CollapsiblePrimitive.Content
      className={cn(
        "overflow-hidden data-[state=closed]:animate-collapsible-up data-[state=open]:animate-collapsible-down motion-reduce:animate-none",
        className
      )}
    >
      <div className="ml-[19px] space-y-2 break-words [overflow-wrap:anywhere] pb-2.5 pr-2 pt-1 text-[12.5px] leading-relaxed text-[#a6aab4]">
        {children}
      </div>
    </CollapsiblePrimitive.Content>
  );
}

export function ExecutionStageMetricRow({
  label,
  value,
  highlight,
}: {
  label: string;
  value: string;
  highlight?: "good" | "warn" | "bad";
}) {
  return (
    <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5 py-0.5">
      <span className="text-[#828794]">{label}</span>
      <span
        className={cn(
          "font-mono-tabular min-w-0 break-words [overflow-wrap:anywhere] text-right text-[12px]",
          highlight === "good"
            ? "text-[#33d17a]"
            : highlight === "warn"
            ? "text-[#f5a524]"
            : highlight === "bad"
            ? "text-[#ff5555]"
            : "text-[#f5f6f8]"
        )}
      >
        {value}
      </span>
    </div>
  );
}

export function ParallelStageGroup({
  label,
  children,
}: {
  label?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="ml-[11px] min-w-0 border-l border-[#252832] pb-1.5 pl-3.5 pt-0.5">
      {label && (
        <div className="mb-1 px-2 text-[11px] font-medium text-[#638cff]">{label}</div>
      )}
      <div className="space-y-0.5">{children}</div>
    </div>
  );
}
