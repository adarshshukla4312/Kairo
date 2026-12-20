"use client";

import * as React from "react";
import { AlertCircle, Bot, Cpu, FileText, Pause, Play, Wrench } from "lucide-react";
import { cn } from "@/lib/utils";

/** What produced the span. Drives the icon and whether the bar uses the primary accent. */
export type SpanKind = "agent" | "model" | "tool" | "io";

/** How the span finished. `cached` means skipped/reused; `error` draws destructive red. */
export type SpanStatus = "ok" | "error" | "cached" | "warn";

export interface TraceSpan {
  /** Stable id. Used for React keys and for `parentId` links. */
  id: string;
  /** Human-readable step name rendered in the name gutter. */
  label: string;
  /** Start offset in milliseconds from the beginning of the run. */
  start: number;
  /** End offset in milliseconds. */
  end: number;
  /** Defaults to `"tool"`. `agent` and `model` spans use the accent color; tools/IO stay neutral. */
  kind?: SpanKind;
  /** Defaults to `"ok"`. */
  status?: SpanStatus;
  /** Id of the parent group this step belongs inside. */
  parentId?: string;
  /** Concise human-readable outcome shown on the right once finished, e.g. `"2 sources"`. */
  detail?: string;
  /** Tokens billed to this span. Animates during replay before settling on `detail`. */
  tokens?: number;
  /** Attempt number. Above 1 renders a `×n` chip next to the label. */
  attempt?: number;
  /** Optional explicit duration label override (e.g. `"< 1 ms"`). */
  displayDur?: string;
}

export interface AgentTraceProps extends React.ComponentProps<"div"> {
  spans: TraceSpan[];
  duration?: number;
  runId?: string;
  model?: string;
  headerTone?: "ok" | "error" | "warn";
  completedLabel?: string;
  selectedSpanId?: string | null;
  defaultTime?: number;
  autoPlay?: boolean;
  loop?: boolean;
  speed?: number;
  holdMs?: number;
  showRuler?: boolean;
  showTransport?: boolean;
  showTokens?: boolean;
  showSpeedToggle?: boolean;
  seekOnSelect?: "start" | "end" | "smart";
  labelWidth?: number;
  rowHeight?: number;
  onSpanSelect?: (span: TraceSpan) => void;
}

interface LaidSpan extends TraceSpan {
  depth: number;
  dur: number;
}

interface RowHandle {
  el: HTMLElement;
  bar: HTMLElement | null;
  meta: HTMLElement | null;
  dur: HTMLElement | null;
  status: HTMLElement | null;
  span: LaidSpan;
  lastP: number;
  lastState: string;
  lastMeta: string;
  lastDur: string;
}

const KIND_ICON = { agent: Bot, model: Cpu, tool: Wrench, io: FileText } as const;
const NICE_TICKS = [10, 25, 50, 100, 250, 500, 1000, 2000, 2500, 5000, 10_000, 30_000, 60_000];

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

const groupDigits = (n: number) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");

const formatMs = (ms: number) =>
  ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(ms < 10_000 ? 2 : 1)}s`;

const metaText = (span: LaidSpan, progress: number, showTokens: boolean) => {
  if (progress < 1) {
    if (span.tokens != null && span.tokens > 0 && showTokens) {
      return `${groupDigits(Math.round(span.tokens * progress))} tk`;
    }
    return "";
  }
  if (span.detail) return span.detail;
  if (span.tokens != null && span.tokens > 0 && showTokens) {
    return `${groupDigits(span.tokens)} tokens`;
  }
  return "";
};

const STATUS_WORD = { queued: "queued", running: "running", done: "succeeded", error: "failed" } as const;

const statusWord = (span: LaidSpan, state: keyof typeof STATUS_WORD) => {
  if (state === "done" && span.status === "cached") return "skipped";
  return STATUS_WORD[state];
};

const useIsomorphicLayoutEffect = typeof window === "undefined" ? React.useEffect : React.useLayoutEffect;

function layout(spans: TraceSpan[]): LaidSpan[] {
  const children = new Map<string, TraceSpan[]>();
  const ids = new Set(spans.map((s) => s.id));
  for (const s of spans) {
    const key = s.parentId && s.parentId !== s.id && ids.has(s.parentId) ? s.parentId : "";
    const list = children.get(key);
    if (list) list.push(s);
    else children.set(key, [s]);
  }
  const out: LaidSpan[] = [];
  const seen = new Set<string>();
  const walk = (parent: string, depth: number) => {
    for (const kid of (children.get(parent) ?? []).slice().sort((a, b) => a.start - b.start)) {
      if (seen.has(kid.id)) continue;
      seen.add(kid.id);
      out.push({ ...kid, depth, dur: Math.max(0, kid.end - kid.start) });
      walk(kid.id, depth + 1);
    }
  };
  walk("", 0);
  for (const s of spans) if (!seen.has(s.id)) out.push({ ...s, depth: 0, dur: Math.max(0, s.end - s.start) });
  return out;
}

interface TraceSpanRowProps {
  span: LaidSpan;
  index: number;
  total: number;
  showTokens: boolean;
  selected: boolean;
  onSelect: (span: LaidSpan) => void;
  register: (index: number, handle: RowHandle | null) => void;
}

export const TraceSpanRow = React.memo(function TraceSpanRow({
  span,
  index,
  total,
  showTokens,
  selected,
  onSelect,
  register,
}: TraceSpanRowProps) {
  const Icon = KIND_ICON[span.kind ?? "tool"];
  const isModelOrAgent = span.kind === "agent" || span.kind === "model";
  const settled = span.status === "error" ? "error" : "done";
  const isSkipped = span.status === "cached";
  const isError = span.status === "error";
  const left = `${(span.start / total) * 100}%`;
  const width = `${Math.max(0, span.dur / total) * 100}%`;
  const finalDurText = span.displayDur ?? (isSkipped && span.dur <= 2 ? "0 ms" : formatMs(span.dur));

  // Disciplined palette: accent blue for AI/router work, muted neutral for tools/checks, red only for errors
  const barFillClass = isError
    ? "bg-[#ff5555]"
    : isSkipped
      ? "border border-dashed border-[#444854] bg-transparent"
      : isModelOrAgent
        ? "bg-[#638cff]"
        : "bg-white/[0.38]";

  return (
    <div
      ref={(node) => {
        register(
          index,
          node
            ? {
                el: node,
                bar: node.querySelector<HTMLElement>("[data-part='bar']"),
                meta: node.querySelector<HTMLElement>("[data-part='meta']"),
                dur: node.querySelector<HTMLElement>("[data-part='dur']"),
                status: node.querySelector<HTMLElement>("[data-part='status']"),
                span,
                lastP: 1,
                lastState: settled,
                lastMeta: metaText(span, 1, showTokens),
                lastDur: finalDurText,
              }
            : null
        );
      }}
      data-slot="trace-span"
      data-state={settled}
      data-selected={selected ? "true" : undefined}
      className={cn(
        "group/row relative flex min-h-[44px] items-center px-[var(--pad)] transition-colors duration-150 [@media(pointer:fine)]:h-[var(--row)] [@media(pointer:fine)]:min-h-0",
        "hover:bg-white/[0.025] active:bg-white/[0.05] data-[selected=true]:bg-[#1b1f2a] data-[state=running]:bg-[#171b24]"
      )}
    >
      {/* Vertical hierarchy hairlines for nested children */}
      {span.depth > 0 && (
        <div aria-hidden="true" className="pointer-events-none absolute inset-y-0 left-[var(--pad)]">
          {Array.from({ length: span.depth }, (_, d) => (
            <span key={d} className="absolute inset-y-0 w-px bg-[#252832]" style={{ left: `${d * 12 + 10}px` }} />
          ))}
        </div>
      )}

      <span data-part="status" className="sr-only">
        {statusWord(span, settled)}
      </span>

      {/* Calm monochrome label column */}
      <button
        type="button"
        data-slot="trace-span-label"
        onClick={() => onSelect(span)}
        aria-label={`${span.label}, ${span.detail ?? span.kind ?? "step"}, ${formatMs(span.dur)}${
          span.attempt != null && span.attempt > 1 ? `, attempt ${span.attempt}` : ""
        }`}
        className="flex min-h-[44px] w-[var(--gutter)] shrink-0 cursor-pointer select-none items-center gap-2 rounded-[6px] py-1 pr-2 text-left outline-none active:bg-white/[0.05] focus-visible:ring-2 focus-visible:ring-[#638cff] [@media(pointer:fine)]:min-h-0"
        style={{ paddingLeft: `${span.depth * 12 + 4}px` }}
      >
        <Icon
          aria-hidden="true"
          className={cn(
            "size-3.5 shrink-0 transition-colors duration-150",
            isError ? "text-[#ff5555]" : "text-[#828794]",
            selected && !isError && "text-[#d2d6df]"
          )}
        />
        <span
          className={cn(
            "truncate font-sans text-[12.5px] font-medium transition-colors duration-150",
            isError ? "text-[#ff5555]" : isSkipped ? "text-[#828794]" : "text-[#e5e7ec]",
            "group-data-[state=queued]/row:text-[#828794]",
            selected && !isError && "text-white"
          )}
        >
          {span.label}
        </span>
        {span.attempt != null && span.attempt > 1 && (
          <span className="font-mono-tabular shrink-0 rounded-[4px] border border-[#2c303c] bg-[#181a1f] px-1 text-[10px] leading-4 text-[#a6aab4]">
            ×{span.attempt}
          </span>
        )}
      </button>

      {/* Proportional execution bar */}
      <div className="relative h-full flex-1">
        <div
          onClick={() => onSelect(span)}
          className="absolute top-1/2 h-2 min-w-[4px] -translate-y-1/2 cursor-pointer overflow-hidden rounded-full"
          style={{ left, width }}
        >
          {!isSkipped && <span aria-hidden="true" className="absolute inset-0 bg-white/[0.07]" />}
          <span
            data-part="bar"
            aria-hidden="true"
            className={cn("absolute inset-0 origin-left rounded-full", barFillClass)}
            style={{ transform: "scaleX(1)" }}
          />
        </div>
      </div>

      {/* Monochrome outcome label + aligned duration */}
      <div
        onClick={() => onSelect(span)}
        className="flex min-h-[44px] w-[var(--meta)] shrink-0 cursor-pointer select-none items-center justify-end gap-2 pl-2 transition-opacity duration-150 active:opacity-75 group-data-[state=queued]/row:opacity-0 [@media(pointer:fine)]:min-h-0"
      >
        {isError && <AlertCircle aria-hidden="true" className="size-3.5 shrink-0 text-[#ff5555]" />}
        <span
          data-part="meta"
          className={cn(
            "hidden truncate font-sans text-[11.5px] @md/trace:inline",
            isError ? "text-[#ff5555]" : "text-[#828794]"
          )}
        >
          {metaText(span, 1, showTokens)}
        </span>
        <span
          data-part="dur"
          className={cn(
            "font-mono-tabular shrink-0 text-[11px]",
            isError ? "text-[#ff5555]" : isSkipped ? "text-[#828794]" : "text-[#d2d6df]"
          )}
        >
          {finalDurText}
        </span>
      </div>
    </div>
  );
});

export function AgentTrace({
  spans,
  duration,
  runId = "Execution Timeline",
  model,
  headerTone = "ok",
  completedLabel,
  selectedSpanId,
  defaultTime,
  autoPlay = false,
  loop = false,
  speed = 0.5,
  holdMs = 900,
  showRuler = true,
  showTransport = true,
  showTokens = true,
  showSpeedToggle = true,
  seekOnSelect = "smart",
  labelWidth = 176,
  rowHeight = 36,
  onSpanSelect,
  className,
  style,
  ref,
  ...rest
}: AgentTraceProps) {
  const rows = React.useMemo(() => layout(spans), [spans]);
  const total = React.useMemo(
    () => Math.max(1, duration ?? rows.reduce((max, s) => Math.max(max, s.end), 0)),
    [rows, duration]
  );
  const initialTime = defaultTime ?? total;

  const rootRef = React.useRef<HTMLDivElement>(null);
  const railRef = React.useRef<HTMLDivElement>(null);
  const playheadRef = React.useRef<HTMLDivElement>(null);
  const sliderFillRef = React.useRef<HTMLDivElement>(null);
  const sliderThumbRef = React.useRef<HTMLDivElement>(null);
  const clockRef = React.useRef<HTMLSpanElement>(null);
  const statusRef = React.useRef<HTMLSpanElement>(null);
  const rowsRef = React.useRef<(RowHandle | null)[]>([]);
  const timeRef = React.useRef(initialTime);
  const playingRef = React.useRef(false);
  const seekRef = React.useRef<(ms: number) => void>(() => {});
  const runRef = React.useRef<(force?: boolean) => void>(() => {});
  const haltRef = React.useRef<() => void>(() => {});
  const [playing, setPlaying] = React.useState(false);
  const [internalSelected, setInternalSelected] = React.useState<string | null>(null);
  const [playbackSpeed, setPlaybackSpeed] = React.useState<number>(speed);

  const activeSelected = selectedSpanId !== undefined ? selectedSpanId : internalSelected;

  const ticks = React.useMemo(() => {
    const step = NICE_TICKS.find((t) => total / t <= 5) ?? total / 4;
    const out: number[] = [];
    for (let t = step; t < total * 0.92; t += step) {
      if (t / total >= 0.14) out.push(t);
    }
    return out;
  }, [total]);

  const opts = React.useRef({ loop, speed: playbackSpeed, holdMs, showTokens, total });
  useIsomorphicLayoutEffect(() => {
    opts.current = { loop, speed: playbackSpeed, holdMs, showTokens, total };
  });

  const registerRow = React.useCallback((index: number, handle: RowHandle | null) => {
    rowsRef.current[index] = handle;
  }, []);

  useIsomorphicLayoutEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    let raf = 0;
    let last = 0;
    let holdUntil = 0;
    let onScreen = true;
    let ariaAt = -1;

    let lastT = "";
    let lastRun = "";
    const paint = () => {
      const t = timeRef.current;
      const o = opts.current;
      const ratioNum = clamp(t / o.total, 0, 1);
      const ratio = ratioNum.toFixed(5);
      if (ratio !== lastT) {
        const pct = `${(ratioNum * 100).toFixed(3)}%`;
        if (playheadRef.current) {
          playheadRef.current.style.transform = `translateX(${pct})`;
        }
        if (sliderFillRef.current) {
          sliderFillRef.current.style.transform = `scaleX(${ratio})`;
        }
        if (sliderThumbRef.current) {
          sliderThumbRef.current.style.transform = `translateX(${pct})`;
        }
        lastT = ratio;
      }

      for (const row of rowsRef.current) {
        if (!row) continue;
        const { span } = row;
        const p = span.dur > 0 ? clamp((t - span.start) / span.dur, 0, 1) : t >= span.start ? 1 : 0;
        if (p !== row.lastP) {
          if (row.bar) row.bar.style.transform = `scaleX(${p.toFixed(4)})`;
          row.lastP = p;
        }
        const state = t < span.start ? "queued" : p < 1 ? "running" : span.status === "error" ? "error" : "done";
        if (state !== row.lastState) {
          row.el.dataset.state = state;
          if (row.status) row.status.textContent = statusWord(span, state);
          row.lastState = state;
        }
        const dur =
          state === "queued"
            ? ""
            : span.displayDur && state !== "running"
              ? span.displayDur
              : span.status === "cached" && span.dur <= 2
                ? "0 ms"
                : formatMs(span.dur * p);
        if (row.dur && dur !== row.lastDur) {
          row.dur.textContent = dur;
          row.lastDur = dur;
        }
        const meta = state === "queued" ? "" : metaText(span, p, o.showTokens);
        if (row.meta && meta !== row.lastMeta) {
          row.meta.textContent = meta;
          row.lastMeta = meta;
        }
      }

      if (clockRef.current) {
        clockRef.current.textContent = `${(t / 1000).toFixed(2)}s / ${(o.total / 1000).toFixed(2)}s`;
      }
      const runState = t >= o.total ? "complete" : "running";
      if (runState !== lastRun) {
        root.dataset.run = runState;
        if (statusRef.current) {
          statusRef.current.textContent =
            runState === "complete"
              ? (completedLabel ?? (headerTone === "error" ? "Blocked" : "Completed"))
              : "Replaying";
        }
        lastRun = runState;
      }

      const rail = playingRef.current ? null : railRef.current;
      const decis = Math.round(t / 100);
      if (rail && decis !== ariaAt) {
        ariaAt = decis;
        rail.setAttribute("aria-valuenow", String(Math.round(t)));
        rail.setAttribute("aria-valuetext", `${formatMs(t)} of ${formatMs(o.total)}`);
      }
    };

    const frame = (now: number) => {
      raf = 0;
      const o = opts.current;
      const dt = Math.min(now - (last || now), 100);
      last = now;
      if (holdUntil > 0) {
        if (now >= holdUntil) {
          holdUntil = 0;
          timeRef.current = 0;
        }
      } else {
        timeRef.current += dt * o.speed;
        if (timeRef.current >= o.total) {
          timeRef.current = o.total;
          if (o.loop) holdUntil = now + o.holdMs;
          else {
            playingRef.current = false;
            setPlaying(false);
          }
        }
      }
      paint();
      if (playingRef.current) raf = requestAnimationFrame(frame);
    };

    const start = (force = false) => {
      if (force) onScreen = true;
      if (!onScreen) {
        const r = root.getBoundingClientRect();
        if (
          r.width > 0 &&
          r.height > 0 &&
          r.bottom > 0 &&
          r.top < window.innerHeight &&
          r.right > 0 &&
          r.left < window.innerWidth
        ) {
          onScreen = true;
        }
      }
      if (raf || !playingRef.current || !onScreen || document.hidden) return;
      last = 0;
      raf = requestAnimationFrame(frame);
    };
    const halt = () => {
      cancelAnimationFrame(raf);
      raf = 0;
    };

    runRef.current = start;
    haltRef.current = halt;
    seekRef.current = (ms: number) => {
      timeRef.current = clamp(ms, 0, opts.current.total);
      holdUntil = 0;
      last = 0;
      paint();
    };

    if (media.matches) {
      timeRef.current = opts.current.total;
    } else if (autoPlay) {
      playingRef.current = true;
      setPlaying(true);
    }
    paint();

    const onVisibility = () => (document.hidden ? halt() : start());
    const onMedia = () => {
      if (!media.matches) return;
      playingRef.current = false;
      setPlaying(false);
      halt();
      seekRef.current(opts.current.total);
    };
    const io = new IntersectionObserver(
      ([entry]) => {
        onScreen = entry?.isIntersecting ?? true;
        if (onScreen) start();
        else halt();
      },
      { threshold: 0, rootMargin: "160px" }
    );

    io.observe(root);
    document.addEventListener("visibilitychange", onVisibility);
    media.addEventListener("change", onMedia);
    start();
    // Drawer slide-ins can finish after initial off-screen IO reports false; re-check once settled
    const settleTimer = window.setTimeout(() => start(), 320);

    return () => {
      window.clearTimeout(settleTimer);
      halt();
      io.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
      media.removeEventListener("change", onMedia);
      runRef.current = () => {};
      haltRef.current = () => {};
      seekRef.current = () => {};
    };
  }, [autoPlay, headerTone, completedLabel]);

  useIsomorphicLayoutEffect(() => {
    rowsRef.current.length = rows.length;
    if (!playingRef.current && defaultTime === undefined) {
      timeRef.current = total;
    }
    seekRef.current(timeRef.current);
  }, [rows, total, showTokens, rowHeight, labelWidth, defaultTime]);

  const appliedDefault = React.useRef(initialTime);
  useIsomorphicLayoutEffect(() => {
    if (appliedDefault.current === initialTime) return;
    appliedDefault.current = initialTime;
    seekRef.current(initialTime);
  }, [initialTime]);

  const togglePlay = () => {
    const next = !playingRef.current;
    if (next && timeRef.current >= total) timeRef.current = 0;
    playingRef.current = next;
    setPlaying(next);
    seekRef.current(timeRef.current);
    if (next) runRef.current(true);
    else haltRef.current();
  };

  const scrubFrom = (clientX: number, el: HTMLElement) => {
    const inset = Number(el.dataset.inset ?? 0);
    const rect = el.getBoundingClientRect();
    const width = rect.width - inset * 2;
    if (width > 0) seekRef.current(((clientX - rect.left - inset) / width) * total);
  };
  const onScrubDown = (e: React.PointerEvent<HTMLElement>) => {
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic events without active pointer capture
    }
    scrubFrom(e.clientX, e.currentTarget);
  };
  const onScrubMove = (e: React.PointerEvent<HTMLElement>) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) scrubFrom(e.clientX, e.currentTarget);
  };
  const onScrubUp = (e: React.PointerEvent<HTMLElement>) => {
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // Pointer capture already released by browser
    }
  };

  // On touch, trace-scrub stays purely tap-to-select so overflow-x-auto and vertical scroll never fight;
  // horizontal scrubbing happens on the dedicated role="slider" playhead.
  const tapOriginRef = React.useRef<{ id: number; x: number; y: number } | null>(null);
  const onOverlayPointerDown = (e: React.PointerEvent<HTMLElement>) => {
    if (e.pointerType === "mouse") {
      onScrubDown(e);
      return;
    }
    tapOriginRef.current = { id: e.pointerId, x: e.clientX, y: e.clientY };
  };
  const onOverlayPointerMove = (e: React.PointerEvent<HTMLElement>) => {
    if (e.pointerType === "mouse") {
      onScrubMove(e);
      return;
    }
    const origin = tapOriginRef.current;
    if (!origin || origin.id !== e.pointerId) return;
    if (Math.hypot(e.clientX - origin.x, e.clientY - origin.y) > 8) {
      tapOriginRef.current = null;
    }
  };
  const onOverlayPointerUp = (e: React.PointerEvent<HTMLElement>) => {
    if (e.pointerType === "mouse") {
      onScrubUp(e);
      return;
    }
    const origin = tapOriginRef.current;
    tapOriginRef.current = null;
    if (!origin || origin.id !== e.pointerId) return;
    if (Math.hypot(e.clientX - origin.x, e.clientY - origin.y) > 8) return;
    // Clean tap on a waterfall bar: select the matching row so touch users can inspect it
    const hitRow = rowsRef.current.find((row) => {
      if (!row) return false;
      const rect = row.el.getBoundingClientRect();
      return e.clientY >= rect.top && e.clientY <= rect.bottom;
    });
    if (hitRow) selectSpan(hitRow.span);
  };
  const onOverlayPointerCancel = (e: React.PointerEvent<HTMLElement>) => {
    tapOriginRef.current = null;
    if (e.pointerType === "mouse") onScrubUp(e);
  };

  const onRailKeyDown = (e: React.KeyboardEvent) => {
    const step = total / 50;
    const delta: Record<string, number> = {
      ArrowRight: step,
      ArrowUp: step,
      ArrowLeft: -step,
      ArrowDown: -step,
      PageUp: step * 10,
      PageDown: step * -10,
    };
    if (e.key === "Home") seekRef.current(0);
    else if (e.key === "End") seekRef.current(total);
    else if (e.key in delta) seekRef.current(timeRef.current + (delta[e.key] ?? 0));
    else return;
    e.preventDefault();
  };

  const onSpanSelectRef = React.useRef(onSpanSelect);
  onSpanSelectRef.current = onSpanSelect;
  const selectSpan = React.useCallback(
    (span: LaidSpan) => {
      setInternalSelected(span.id);
      if (seekOnSelect === "start") {
        seekRef.current(span.start);
      } else if (seekOnSelect === "end") {
        seekRef.current(span.end);
      } else {
        if (playingRef.current) {
          seekRef.current(span.start);
        } else if (timeRef.current < span.end) {
          seekRef.current(span.end);
        }
      }
      onSpanSelectRef.current?.(span);
    },
    [seekOnSelect]
  );

  const trackBox = "absolute left-[calc(var(--gutter)+var(--pad))] right-[calc(var(--meta)+var(--pad))]";
  const initialRatio = clamp(initialTime / total, 0, 1);
  const initialPct = `${(initialRatio * 100).toFixed(3)}%`;

  return (
    <div
      ref={(node) => {
        rootRef.current = node;
        if (typeof ref === "function") ref(node);
        else if (ref) ref.current = node;
      }}
      data-slot="agent-trace"
      style={
        {
          "--label-w": `${labelWidth}px`,
          "--row": `${rowHeight}px`,
          "--pad": "0.75rem",
          ...style,
        } as React.CSSProperties
      }
      className={cn(
        "group/trace @container/trace w-full overflow-hidden rounded-[12px] border border-[#22252e] bg-[#0b0c0f] text-[#f5f6f8]",
        className
      )}
      {...rest}
    >
      {/* Clean header — no decorative dots */}
      <div data-slot="trace-header" className="flex items-center gap-2 border-b border-[#1d2028] bg-[#111216] px-3 py-2.5">
        <span className="truncate text-[12.5px] font-medium leading-none text-[#f5f6f8]">{runId}</span>
        {model && (
          <span className="hidden truncate text-[11.5px] leading-none text-[#828794] @sm/trace:inline">
            · {model}
          </span>
        )}
        <span
          ref={statusRef}
          className={cn(
            "font-mono-tabular ml-auto shrink-0 rounded-full border px-2 py-0.5 text-[10.5px] leading-4",
            headerTone === "error"
              ? "border-[#ff5555]/40 bg-[#2e1214] text-[#ff5555]"
              : "border-[#262932] bg-[#181a1f] text-[#a6aab4]"
          )}
        >
          {completedLabel ?? (headerTone === "error" ? "Blocked" : "Completed")}
        </span>
      </div>

      <div
        className={cn(
          "relative",
          "[--gutter:116px] [--meta:4.5rem]",
          "@xs/trace:[--gutter:140px] @xs/trace:[--meta:5rem]",
          "@md/trace:[--gutter:var(--label-w)] @md/trace:[--meta:9rem]"
        )}
      >
        {showRuler && (
          <div
            data-slot="trace-ruler"
            onPointerDown={onScrubDown}
            onPointerMove={onScrubMove}
            onPointerUp={onScrubUp}
            onPointerCancel={onScrubUp}
            onLostPointerCapture={onScrubUp}
            className="relative h-6 cursor-ew-resize touch-none border-b border-[#1b1d24] select-none @max-sm/trace:hidden"
          >
            <div className={cn(trackBox, "inset-y-0")}>
              <span className="font-mono-tabular absolute left-0 top-1.5 text-[10px] leading-none text-[#828794]">
                0 ms
              </span>
              {ticks.map((t) => (
                <span
                  key={t}
                  className="font-mono-tabular absolute top-1.5 -translate-x-1/2 text-[10px] leading-none text-[#828794]"
                  style={{ left: `${(t / total) * 100}%` }}
                >
                  {t < 1000 ? `${Math.round(t)}ms` : `${Number((t / 1000).toFixed(2))}s`}
                </span>
              ))}
            </div>
          </div>
        )}

        <div className="relative py-1">
          {showRuler && (
            <div aria-hidden="true" className={cn(trackBox, "inset-y-0 @max-sm/trace:hidden")}>
              {ticks.map((t) => (
                <span
                  key={t}
                  className="absolute inset-y-0 w-px bg-[#1b1e26]"
                  style={{ left: `${(t / total) * 100}%` }}
                />
              ))}
            </div>
          )}

          <ol aria-label={`Execution steps in ${runId}`} className="relative">
            {rows.map((span, i) => (
              <li key={span.id}>
                <TraceSpanRow
                  span={span}
                  index={i}
                  total={total}
                  showTokens={showTokens}
                  selected={activeSelected === span.id}
                  onSelect={selectSpan}
                  register={registerRow}
                />
              </li>
            ))}
          </ol>

          <div aria-hidden="true" className={cn(trackBox, "pointer-events-none inset-y-0")}>
            <div ref={playheadRef} className="relative h-full w-full" style={{ transform: `translateX(${initialPct})` }}>
              <span className="absolute inset-y-0 w-px bg-[#638cff]/65" />
              <span className="absolute top-0 size-1.5 -translate-x-[2.5px] rotate-45 bg-[#638cff]" />
            </div>
          </div>

          <div
            data-slot="trace-scrub"
            onPointerDown={onOverlayPointerDown}
            onPointerMove={onOverlayPointerMove}
            onPointerUp={onOverlayPointerUp}
            onPointerCancel={onOverlayPointerCancel}
            onLostPointerCapture={onOverlayPointerCancel}
            className={cn(trackBox, "inset-y-0 select-none [touch-action:pan-x_pan-y] [@media(pointer:fine)]:cursor-ew-resize")}
          />
        </div>
      </div>

      {showTransport && (
        <div className="flex items-center gap-2 border-t border-[#1d2028] bg-[#111216] px-2.5 py-2 sm:gap-2.5 sm:px-3">
          <button
            type="button"
            data-slot="cta-primary"
            onClick={togglePlay}
            aria-label={playing ? "Pause timeline replay" : "Replay execution timeline"}
            title={playing ? "Pause replay" : "Replay execution timeline"}
            className={cn(
              "relative flex size-8 shrink-0 cursor-pointer select-none items-center justify-center rounded-full bg-[#0007cd] text-[#f5f6f8]",
              "transition-[background-color,transform] duration-150 outline-none hover:bg-[#1422e8] active:scale-[0.94] active:bg-[#0005a3] focus-visible:ring-2 focus-visible:ring-[#638cff] focus-visible:ring-offset-2 focus-visible:ring-offset-[#111216]",
              "before:absolute before:-inset-1.5 before:content-['']"
            )}
          >
            {playing ? (
              <Pause aria-hidden="true" className="size-3.5 fill-current" />
            ) : (
              <Play aria-hidden="true" className="size-3.5 translate-x-px fill-current" />
            )}
          </button>

          <div
            ref={railRef}
            role="slider"
            tabIndex={0}
            aria-label="Execution timeline playhead"
            aria-valuemin={0}
            aria-valuemax={Math.round(total)}
            aria-valuenow={Math.round(clamp(initialTime, 0, total))}
            data-inset="6"
            onPointerDown={onScrubDown}
            onPointerMove={onScrubMove}
            onPointerUp={onScrubUp}
            onPointerCancel={onScrubUp}
            onLostPointerCapture={onScrubUp}
            onKeyDown={onRailKeyDown}
            className="relative h-11 flex-1 cursor-ew-resize touch-none rounded-md outline-none select-none focus-visible:ring-2 focus-visible:ring-[#638cff] [@media(pointer:fine)]:h-8"
          >
            <div className="absolute inset-x-1.5 top-1/2 h-1 -translate-y-1/2 overflow-hidden rounded-full bg-white/[0.1]">
              <div
                ref={sliderFillRef}
                aria-hidden="true"
                className="h-full w-full origin-left bg-[#638cff]"
                style={{ transform: `scaleX(${initialRatio.toFixed(5)})` }}
              />
            </div>
            <div aria-hidden="true" className="pointer-events-none absolute inset-y-0 right-1.5 left-1.5">
              <div ref={sliderThumbRef} className="relative h-full w-full" style={{ transform: `translateX(${initialPct})` }}>
                <span className="absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[#111216] bg-[#638cff]" />
              </div>
            </div>
          </div>

          {showSpeedToggle && (
            <button
              type="button"
              onClick={() => setPlaybackSpeed((s) => (s === 0.5 ? 1 : s === 1 ? 0.25 : 0.5))}
              title="Toggle replay playback speed"
              className="font-mono-tabular relative shrink-0 select-none rounded-[6px] border border-[#262932] bg-[#181a1f] px-2 py-1.5 text-[11px] text-[#a6aab4] transition-[border-color,color,transform] duration-150 before:absolute before:-inset-1.5 before:content-[''] hover:border-[#363b47] hover:text-[#f5f6f8] active:scale-[0.95] active:border-[#638cff]/50 active:text-[#f5f6f8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(pointer:fine)]:px-1.5 [@media(pointer:fine)]:py-0.5 [@media(pointer:fine)]:text-[10.5px] [@media(pointer:fine)]:before:hidden"
            >
              {playbackSpeed}×
            </button>
          )}

          <span
            ref={clockRef}
            className="font-mono-tabular w-auto shrink-0 text-right text-[10.5px] text-[#828794] sm:w-[6.5rem] sm:text-[11px]"
          />
        </div>
      )}
    </div>
  );
}

export default AgentTrace;
