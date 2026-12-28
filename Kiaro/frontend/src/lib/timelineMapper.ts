import type { CallTelemetry, TelemetryTrace } from "@/types/kairo";
import type { TraceSpan } from "@/components/ui/agent-trace";
import { getPlanLabel, type StageDetailMetric } from "./dagMapper";
import {
  friendlyModelDesc,
  humanizeRouterName,
  humanizeSearchProvider,
  isLlmProvider,
  shortModelName as shortModel,
  timelineModelName as timelineModel,
} from "./modelLabels";

export type HumanOutcome = "passed" | "blocked" | "skipped" | "warning" | "info";

export interface HumanSpanDetail {
  id: string;
  stepGroup: string;
  title: string;
  badge: string;
  outcome: HumanOutcome;
  durationLabel: string;
  whatHappened: string;
  whyChosen: string;
  metrics: StageDetailMetric[];
}

export interface OrderedStepNode {
  id: string;
  depth: number;
  hasChildren: boolean;
}

export interface HumanTimelineDag {
  runLabel: string;
  modelSummary: string;
  headline: string;
  narrative: string;
  narrativeOutcome: HumanOutcome;
  spans: TraceSpan[];
  totalMs: number;
  defaultSelectedId: string;
  orderedSteps: OrderedStepNode[];
  detailsById: Record<string, HumanSpanDetail>;
}

function fmtDur(ms: number): string {
  if (ms <= 0.4) return "0 ms";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)}s`;
}

function fmtMs(ms: number): string {
  if (ms <= 0) return "0 ms";
  if (ms < 0.05) return "< 0.1 ms";
  if (ms < 10) return `${ms.toFixed(1)} ms`;
  return fmtDur(ms);
}

function humanVetoShort(reason: string | null): string {
  if (!reason) return "Full route";
  if (reason.includes("high_risk")) return "Safety topic";
  if (reason.includes("math")) return "Math check";
  if (reason.includes("visual")) return "Visual input";
  if (reason.includes("kb")) return "KB lookup";
  if (reason.includes("length")) return "Multi-part";
  if (reason.includes("stt")) return "Voice check";
  return "Full route";
}

function humanVetoClause(reason: string | null): string {
  if (!reason) return "the classifier sent it to the full intent router";
  if (reason.includes("high_risk")) return "health or safety words triggered a full safety review";
  if (reason.includes("math")) return "numbers in the prompt flagged a need for exact calculation tools";
  if (reason.includes("visual")) return "a visual reference triggered full vision routing";
  if (reason.includes("kb")) return "topic keywords pointed to your saved local guides";
  if (reason.includes("length")) return "a longer multi-part request needed deeper analysis";
  if (reason.includes("stt")) return "voice transcript confidence was low enough to verify intent";
  return "mixed signals required the full router";
}

const HUMAN_CONTRIB_REASONS: Record<string, string> = {
  agree_pos: "both independent models agreed on the answer",
  kb_grounded: "the reply matched a saved local guide",
  web_grounded: "live search results backed the facts",
  verified: "a second model audited the answer",
  tool_match: "the numbers checked out against local math tools",
  high_risk: "a stricter confidence bar applied for safety topics",
  irreducible_ambiguity: "missing user details held back a guess",
  complexity: "multi-step complexity lowered raw certainty slightly",
  router_entropy: "mixed intent signals required caution",
  agree_neg: "the two models disagreed initially",
  trap_risk: "tricky phrasing raised caution",
  reasoning_ratio: "extended reasoning tokens were spent",
  truncated: "the output neared its length cap",
  empty_ans: "a model returned an empty reply",
};

function buildOrderedSteps(spans: TraceSpan[]): OrderedStepNode[] {
  const children = new Map<string, TraceSpan[]>();
  const ids = new Set(spans.map((s) => s.id));
  for (const s of spans) {
    const key = s.parentId && s.parentId !== s.id && ids.has(s.parentId) ? s.parentId : "";
    const list = children.get(key);
    if (list) list.push(s);
    else children.set(key, [s]);
  }
  const out: OrderedStepNode[] = [];
  const seen = new Set<string>();
  const walk = (parent: string, depth: number) => {
    for (const kid of (children.get(parent) ?? []).slice().sort((a, b) => a.start - b.start)) {
      if (seen.has(kid.id)) continue;
      seen.add(kid.id);
      const kids = children.get(kid.id) ?? [];
      out.push({ id: kid.id, depth, hasChildren: kids.length > 0 });
      walk(kid.id, depth + 1);
    }
  };
  walk("", 0);
  return out;
}

function buildBaselineTimeline(trace: TelemetryTrace, arch: string): HumanTimelineDag {
  const calls = trace.calls || [];
  const primary = calls.find((c) => isLlmProvider(c.provider));
  const modelName = primary ? shortModel(primary.model) : "Baseline Large Model";
  const llmMs = Math.max(10, primary?.wall_ms ?? trace.wall_ms);
  const totalMs = Math.max(20, trace.wall_ms, llmMs + 4);
  const tokens = primary ? primary.prompt_tokens + primary.completion_tokens : trace.total_tokens;

  const spans: TraceSpan[] = [
    {
      id: "base-skip",
      label: "Safety & smart checks",
      start: 0,
      end: 2,
      kind: "tool",
      status: "cached",
      detail: "Skipped",
    },
    {
      id: "base-llm",
      label: `Single pass · ${modelName}`,
      start: 0,
      end: llmMs,
      kind: "model",
      status: primary && !primary.ok ? "error" : "ok",
      tokens,
      detail: primary && !primary.ok ? "Failed" : "Unverified",
    },
  ];

  const detailsById: Record<string, HumanSpanDetail> = {
    "base-skip": {
      id: "base-skip",
      stepGroup: "Baseline Setup",
      title: "Safety filter, search & router left off",
      badge: "Skipped",
      outcome: "skipped",
      durationLabel: "0 ms",
      whatHappened: `In "${getPlanLabel(trace.plan, arch)}" mode, KAIRO bypassed prompt safety screening, local guides, and web search, sending your raw question straight to one large model.`,
      whyChosen: "This baseline deliberately strips away routing and retrieval so you can compare a raw single-model pass side by side against KAIRO's adaptive pipeline.",
      metrics: [
        { label: "Prompt injection shield", value: "Off" },
        { label: "Web & local RAG search", value: "Off" },
      ],
    },
    "base-llm": {
      id: "base-llm",
      stepGroup: "Baseline Generation",
      title: friendlyModelDesc(primary?.model || "baseline-large"),
      badge: primary?.ok === false ? "Error" : "Unverified pass",
      outcome: primary?.ok === false ? "blocked" : "info",
      durationLabel: fmtDur(llmMs),
      whatHappened: primary?.ok === false
        ? `The baseline provider request failed with: ${primary.error || "upstream error"}.`
        : `${modelName} wrote the entire answer in one ungrounded pass without live search citations or a second model checking its work.`,
      whyChosen: "Using one large fixed model shows the latency cost of always routing everything to a heavyweight LLM even on straightforward questions.",
      metrics: [
        { label: "Model", value: friendlyModelDesc(primary?.model || "baseline-large") },
        { label: "Response time", value: fmtDur(llmMs) },
        { label: "Tokens processed", value: `${tokens} tokens` },
        { label: "Estimated cloud cost", value: `$${trace.cost.total_equiv_usd.toFixed(5)}` },
      ],
    },
  };

  return {
    runLabel: getPlanLabel(trace.plan, arch),
    modelSummary: `${modelName} · baseline`,
    headline: `Answered in one direct model call (${fmtDur(trace.wall_ms)})`,
    narrative: `Your message went straight to ${modelName} with no security screening, no live search, and no verification step.`,
    narrativeOutcome: trace.under_sla ? "info" : "warning",
    spans,
    totalMs,
    defaultSelectedId: "base-llm",
    orderedSteps: buildOrderedSteps(spans),
    detailsById,
  };
}

function buildNarrative(trace: TelemetryTrace): { headline: string; narrative: string; outcome: HumanOutcome } {
  const dur = fmtDur(trace.wall_ms);
  const citations = trace.citations || [];
  const webCount = citations.filter((c) => c.kind === "web").length;
  const kbCount = citations.filter((c) => c.kind === "kb").length;

  if (trace.blocked && trace.security.source.startsWith("direct_")) {
    return {
      headline: `Blocked locally on CPU in ${dur}`,
      narrative: "Local Prompt Guard spotted an attempt to override instructions and stopped execution before any cloud AI model saw your prompt.",
      outcome: "blocked",
    };
  }
  if (trace.blocked) {
    return {
      headline: `Blocked unsafe web or guide text in ${dur}`,
      narrative: "Fetched snippets contained hidden instructions trying to hijack the model, so KAIRO dropped the context before running generation.",
      outcome: "blocked",
    };
  }
  if (trace.plan === "P_STOP_MISSING_CAMERA") {
    return {
      headline: "Paused because an image is needed",
      narrative: "Your question points to something visual that cannot be seen yet, so KAIRO asked for a camera frame or photo before guessing.",
      outcome: "warning",
    };
  }
  if (trace.plan === "P_STOP_INCOHERENT") {
    return {
      headline: "Paused because audio sounded unclear",
      narrative: "Background noise distorted the transcript too much to recover a clear request, so KAIRO asked you to repeat before spending cloud compute.",
      outcome: "warning",
    };
  }
  if (trace.plan === "P1_VOI_CLARIFY") {
    return {
      headline: `Asked for missing details first (${dur})`,
      narrative: "A critical parameter was left out of the prompt, so KAIRO asked one quick question up front so you do not act on an arbitrary guess.",
      outcome: "warning",
    };
  }
  if (trace.plan === "P4_SPEC_PARALLEL_VERIFY") {
    const contextParts: string[] = [];
    if (kbCount > 0) contextParts.push(`${kbCount} saved safety guide${kbCount > 1 ? "s" : ""}`);
    if (webCount > 0) contextParts.push(`${webCount} live web page${webCount > 1 ? "s" : ""}`);
    const contextClause = contextParts.length > 0 ? `checked ${contextParts.join(" and ")}, and ` : "";
    const verifyClause = trace.cross_family_agree
      ? "Both models agreed on the answer."
      : "A reconciler stepped in to merge a slight difference safely.";
    return {
      headline: `Double-checked by two AI models in ${dur}`,
      narrative: `High-stakes risk triggered extra scrutiny. KAIRO ${contextClause}ran two separate AI models at the same time. ${verifyClause}`,
      outcome: trace.abstained ? "blocked" : trace.cross_family_agree ? "passed" : "warning",
    };
  }
  if (trace.plan === "P3_WEB_FAST_SYNTH") {
    return {
      headline:
        webCount > 0
          ? `Grounded in ${webCount} live web page${webCount === 1 ? "" : "s"} (${dur})`
          : `Answered with web-checked synthesis (${dur})`,
      narrative: "This asked for fresh real-world information, so KAIRO searched the web alongside intent routing and summarized the results concisely.",
      outcome: trace.under_sla ? "passed" : "warning",
    };
  }
  if (trace.plan === "P3_REASON_SINGLE") {
    const prim = (trace.calls || []).find((c) => isLlmProvider(c.provider) && (c.role === "primary" || c.role === "primary_hedge"));
    const primLabel = prim ? shortModel(prim.model) : "our reasoning model";
    return {
      headline: `Solved with exact tools and deeper reasoning (${dur})`,
      narrative: `Multi-step math or logic flagged a need for precision. Local CPU tools handled exact arithmetic first before ${primLabel} built the final reply.`,
      outcome: trace.under_sla ? "passed" : "warning",
    };
  }
  if (trace.plan === "P_VISION_LARGE" || trace.plan === "P_VISION_SMALL") {
    const visCalls = (trace.calls || []).filter((c) => isLlmProvider(c.provider));
    const vis =
      visCalls.find((c) => c.role === "primary_hedge" && c.ok) ||
      visCalls.find((c) => c.role === "escalated" && c.ok) ||
      visCalls.find((c) => c.role === "primary" || c.role === "primary_hedge" || c.role === "escalated");
    const visLabel = vis ? shortModel(vis.model) : "our multimodal vision model";
    return {
      headline: `Read your image safely in ${dur}`,
      narrative: `Your image was compressed locally to ${trace.image_sent_kb} KB and inspected with ${visLabel}.`,
      outcome: trace.under_sla ? "passed" : "warning",
    };
  }
  if (trace.signals.skipped_clef) {
    return {
      headline: `Instant fast-path reply in ${dur}`,
      narrative: "Local CPU gates confirmed in a few milliseconds that your question is simple and safe, so KAIRO skipped the cloud router to save around 250 ms.",
      outcome: "passed",
    };
  }
  return {
    headline: `Answered in ${dur}${kbCount > 0 ? ` from ${kbCount} local guide${kbCount === 1 ? "" : "s"}` : ""}`,
    narrative: kbCount > 0
      ? `Matched ${kbCount} saved guide${kbCount === 1 ? "" : "s"} in your local knowledge base and answered directly with zero web search.`
      : "Scored intent cleanly and answered directly using our fast model.",
    outcome: trace.under_sla ? "passed" : "warning",
  };
}

export function mapTraceToTimeline(trace: TelemetryTrace): HumanTimelineDag {
  const baselineArch = trace.tool_outputs?.baseline_arch as string | undefined;
  if (baselineArch) {
    return buildBaselineTimeline(trace, baselineArch);
  }

  const sec = trace.security;
  const gates = trace.gates;
  const sig = trace.signals;
  const directBlocked = trace.blocked && sec.source.startsWith("direct_");
  const indirectBlocked = trace.blocked && !sec.source.startsWith("direct_");

  const spans: TraceSpan[] = [];
  const detailsById: Record<string, HumanSpanDetail> = {};

  // -----------------------------------------------------------------------
  // Stage 1: Local Safety & Speed Triage (CPU parallel)
  // -----------------------------------------------------------------------
  const pgEnd = Math.max(2, sec.latency_ms);
  const simpleEnd = Math.max(2, gates.simple_latency_ms);
  const webGateEnd = Math.max(2, gates.web_latency_ms);
  const s1End = Math.max(pgEnd, simpleEnd, webGateEnd);

  spans.push({
    id: "s1",
    label: "1. Safety & triage",
    start: 0,
    end: s1End,
    kind: "agent",
    status: directBlocked ? "error" : sec.status === "borderline" ? "warn" : "ok",
    detail: directBlocked ? "Blocked" : "3 checks",
  });
  detailsById["s1"] = {
    id: "s1",
    stepGroup: "Stage 1 · On-Device Screening",
    title: "Local Safety & Speed Triage",
    badge: directBlocked ? "Stopped unsafe input" : "3 parallel checks",
    outcome: directBlocked ? "blocked" : "passed",
    durationLabel: fmtDur(s1End),
    whatHappened: `Three local CPU models ran simultaneously right as your message arrived: prompt injection screening, fast-path triage, and live-web detection. Overlapping them on threads kept the combined wait down to ${fmtDur(s1End)}.`,
    whyChosen: "Filtering unsafe inputs and easy questions on local CPU avoids wasting network round trips and API dollars before real routing begins.",
    metrics: [
      { label: "Where it ran", value: "Local CPU (parallel)" },
      { label: "Combined wait", value: fmtDur(s1End) },
      { label: "Prompt safety", value: directBlocked ? "Blocked" : "Safe", highlight: directBlocked ? "bad" : undefined },
    ],
  };

  spans.push({
    id: "s1-guard",
    label: "Prompt safety",
    parentId: "s1",
    start: 0,
    end: pgEnd,
    kind: "io",
    status: directBlocked ? "error" : sec.status === "borderline" ? "warn" : "ok",
    detail: directBlocked ? "Blocked!" : sec.status === "borderline" ? "Caution" : "Safe",
  });
  detailsById["s1-guard"] = {
    id: "s1-guard",
    stepGroup: "Stage 1 · Security Shield",
    title: "Prompt Injection & Safety Check",
    badge: directBlocked ? "Threat caught" : sec.status === "borderline" ? "Careful mode" : "Safe input",
    outcome: directBlocked ? "blocked" : sec.status === "borderline" ? "warning" : "passed",
    durationLabel: fmtDur(sec.latency_ms),
    whatHappened: directBlocked
      ? `Local Prompt Guard 22M scored your input at ${Math.round(sec.malicious_prob * 100)}% injection risk. It flagged an instruction override attempt and terminated the request immediately.`
      : sec.status === "borderline"
        ? `Prompt Guard saw slightly unusual phrasing (${Math.round(sec.malicious_prob * 100)}% risk), so KAIRO wrapped the query inside strict XML boundaries while letting the request proceed.`
        : `Local Prompt Guard 22M scanned your text on CPU and scored attack risk at ${Math.round(sec.malicious_prob * 100)}%, clearing it to enter the pipeline.`,
    whyChosen: sec.engine.includes("local")
      ? "Running the quantized 22M model directly inside the API container drops check time from over 200 ms to ~20 ms and costs zero dollars per message."
      : "Scanning incoming prompts before routing protects system prompts and downstream tools from hijacking.",
    metrics: [
      { label: "Risk score", value: `${Math.round(sec.malicious_prob * 100)}%`, highlight: directBlocked ? "bad" : undefined },
      { label: "Scanner", value: sec.engine.includes("local") ? "Local Prompt Guard 22M" : "Groq Prompt Guard" },
      { label: "Time taken", value: fmtDur(sec.latency_ms) },
    ],
  };

  spans.push({
    id: "s1-simple",
    label: "Fast-path check",
    parentId: "s1",
    start: 0,
    end: simpleEnd,
    kind: "tool",
    status: gates.simple_passed ? "ok" : "cached",
    detail: gates.simple_passed ? "Shortcut" : humanVetoShort(gates.safety_veto_reason),
  });
  const pSimplePct = Math.round(gates.p_simple * 100);
  detailsById["s1-simple"] = {
    id: "s1-simple",
    stepGroup: "Stage 1 · Speed Optimizer",
    title: "Instant Fast-Path Check",
    badge: gates.simple_passed ? "Shortcut taken" : "Full route needed",
    outcome: gates.simple_passed ? "passed" : "skipped",
    durationLabel: fmtDur(gates.simple_latency_ms),
    whatHappened: gates.simple_passed
      ? `Our local embedding classifier scored this at ${pSimplePct}% simplicity with zero safety or tool vetoes, letting KAIRO skip cloud intent routing.`
      : `The local classifier scored simplicity at ${pSimplePct}%, and ${humanVetoClause(gates.safety_veto_reason)}. KAIRO held back the shortcut.`,
    whyChosen: gates.simple_passed
      ? "General knowledge facts do not benefit from a 250 ms cloud routing hop when a fast small model answers them directly."
      : "Holding back the shortcut on medical, math, or complex queries ensures KAIRO picks the right tools and verification model instead of guessing fast.",
    metrics: [
      { label: "Match score", value: `${pSimplePct}%` },
      { label: "Decision", value: gates.simple_passed ? "Take fast shortcut" : humanVetoShort(gates.safety_veto_reason) },
      { label: "Time taken", value: fmtDur(gates.simple_latency_ms) },
    ],
  };

  spans.push({
    id: "s1-web",
    label: "Web-need check",
    parentId: "s1",
    start: 0,
    end: webGateEnd,
    kind: "tool",
    status: gates.web_triggered ? "ok" : "cached",
    detail: gates.web_triggered ? "Queued" : "No web",
  });
  const pWebPct = Math.round(gates.p_web * 100);
  detailsById["s1-web"] = {
    id: "s1-web",
    stepGroup: "Stage 1 · Freshness Detector",
    title: "Live Web Intent Check",
    badge: gates.web_triggered ? "Search started" : "Not needed",
    outcome: gates.web_triggered ? "info" : "skipped",
    durationLabel: fmtDur(gates.web_latency_ms),
    whatHappened: gates.web_triggered
      ? `The local freshness gate scored web likelihood at ${pWebPct}%, so KAIRO launched live web search right away alongside the cloud router.`
      : `Freshness scoring came back at ${pWebPct}%, confirming your prompt does not rely on live news, prices, or current events. Web search stayed off.`,
    whyChosen: gates.web_triggered
      ? "Starting web search at the exact same moment as intent analysis hides search latency instead of adding another second of serial wait."
      : "Skipping unnecessary web searches saves ~$0.004 per query and keeps static answers under half a second.",
    metrics: [
      { label: "Live-web score", value: `${pWebPct}%` },
      { label: "Decision", value: gates.web_triggered ? "Queue parallel search" : "Skip web search" },
      { label: "Time taken", value: fmtDur(gates.web_latency_ms) },
    ],
  };

  if (directBlocked) {
    const haltEnd = Math.max(s1End + 4, trace.wall_ms);
    spans.push({
      id: "s-halt",
      label: "2. Stopped safely",
      start: s1End,
      end: haltEnd,
      kind: "io",
      status: "error",
      detail: "0 AI calls",
    });
    detailsById["s-halt"] = {
      id: "s-halt",
      stepGroup: "Stage 2 · Early Exit",
      title: "Execution Cut Off Cleanly",
      badge: "0 models called",
      outcome: "blocked",
      durationLabel: fmtDur(haltEnd - s1End),
      whatHappened: "KAIRO closed routing, web search, and model generation right after Stage 1 and returned the safety termination message.",
      whyChosen: "Cutting the request here ensures untrusted prompt instructions never touch an LLM and cloud token cost stays strictly at zero.",
      metrics: [
        { label: "Cloud models called", value: "0" },
        { label: "Total time", value: fmtDur(trace.wall_ms) },
        { label: "Cloud cost", value: "$0.00000" },
      ],
    };

    const nar = buildNarrative(trace);
    return {
      runLabel: getPlanLabel(trace.plan),
      modelSummary: "Local Guard 22M · 0 AI calls",
      headline: nar.headline,
      narrative: nar.narrative,
      narrativeOutcome: nar.outcome,
      spans,
      totalMs: Math.max(trace.wall_ms, haltEnd),
      defaultSelectedId: "s1-guard",
      orderedSteps: buildOrderedSteps(spans),
      detailsById,
    };
  }

  // -----------------------------------------------------------------------
  // Stage 2: Intent Understanding & Grounding
  // -----------------------------------------------------------------------
  const clefCall = trace.calls.find((c) => c.role === "router");
  const webCall = trace.calls.find((c) => c.role === "web_search");
  const routerLabel = humanizeRouterName(clefCall?.model || trace.router_model);
  const webProviderLabel = humanizeSearchProvider(webCall);
  const kbHits = trace.citations.filter((c) => c.kind === "kb");
  const webResults = (trace.tool_outputs?.web_results as Array<{ title?: string }> | undefined) || [];
  const calcHits = (trace.tool_outputs?.calc_hits as unknown[] | undefined) || [];
  const unitHits = (trace.tool_outputs?.unit_hits as unknown[] | undefined) || [];
  const hasCalc = calcHits.length > 0 || unitHits.length > 0;
  const clefDur = Math.max(0, clefCall?.wall_ms ?? 0);
  const webDur = Math.max(0, webCall?.wall_ms ?? 0);

  let s2End = s1End;
  const s2Children: TraceSpan[] = [];

  if (sig.skipped_clef && !webCall && kbHits.length === 0 && !hasCalc && trace.image_sent_kb <= 0) {
    const skipEnd = s1End + Math.max(3, trace.wall_ms * 0.015);
    spans.push({
      id: "s2-router",
      label: "2. Intent router",
      start: s1End,
      end: skipEnd,
      kind: "agent",
      status: "cached",
      detail: "Skipped (~250ms saved)",
    });
    detailsById["s2-router"] = {
      id: "s2-router",
      stepGroup: "Stage 2 · Smart Bypass",
      title: "Skipped Cloud Intent Router",
      badge: "Saved ~250 ms",
      outcome: "skipped",
      durationLabel: "0 ms",
      whatHappened: "Stage 1 already cleared this as safe and straightforward, so KAIRO bypassed the cloud intent analyzer completely.",
      whyChosen: "Cutting out an extra network hop shaves roughly a quarter-second off response time and removes router fees on direct questions.",
      metrics: [
        { label: "Latency saved", value: "~250 ms" },
        { label: "Router fee saved", value: "$0.00005" },
      ],
    };
    s2End = skipEnd;
  } else {
    const s2GroupId = "s2";
    const routerOutcome: HumanOutcome = indirectBlocked
      ? "blocked"
      : sig.high_risk >= 0.55 || sig.irreducible_ambiguity >= 0.58
        ? "warning"
        : "passed";
    const routerStart = s1End;
    const routerEnd = sig.skipped_clef ? routerStart + 3 : routerStart + Math.max(12, clefDur);
    s2End = Math.max(s2End, routerEnd);

    const riskWord =
      sig.high_risk >= 0.55
        ? "High risk"
        : sig.irreducible_ambiguity >= 0.58 && trace.plan === "P1_VOI_CLARIFY"
          ? "Needs info"
          : sig.trap_risk >= 0.5
            ? "Trap check"
            : webCall
              ? "Needs web"
              : "Standard";

    s2Children.push({
      id: "s2-router",
      label: "Intent & risk",
      parentId: s2GroupId,
      start: routerStart,
      end: routerEnd,
      kind: "agent",
      status: sig.skipped_clef ? "cached" : routerOutcome === "warning" ? "warn" : "ok",
      detail: sig.skipped_clef ? "Skipped" : riskWord,
    });
    detailsById["s2-router"] = sig.skipped_clef
      ? {
          id: "s2-router",
          stepGroup: "Stage 2 · Smart Bypass",
          title: "Cloud Intent Router Skipped",
          badge: "Saved ~250 ms",
          outcome: "skipped",
          durationLabel: "0 ms",
          whatHappened: "Local checks passed cleanly in Stage 1, so KAIRO skipped calling the cloud router.",
          whyChosen: "Keeping routing local on easy prompts keeps response times fast without giving up accuracy.",
          metrics: [{ label: "Router cost", value: "$0.00000" }],
        }
      : {
          id: "s2-router",
          stepGroup: "Stage 2 · Understanding Intent",
          title: "Intent, Risk & Context Check",
          badge: riskWord,
          outcome: routerOutcome,
          durationLabel: fmtDur(clefDur),
          whatHappened:
            trace.plan === "P1_VOI_CLARIFY"
              ? `${routerLabel} scored missing context at ${Math.round(sig.irreducible_ambiguity * 100)}%, spotting that vital details were absent before generation started.`
              : sig.high_risk >= 0.55 || sig.trap_risk >= 0.5
                ? `${routerLabel} flagged elevated stakes (${Math.round(sig.high_risk * 100)}% risk, ${sig.complexity_choice} difficulty) in ${fmtDur(clefDur)} and escalated the plan to parallel cross-model checking.`
                : `${routerLabel} scored difficulty (${sig.complexity_choice}), safety risk (${Math.round(sig.high_risk * 100)}%), and tool requirements in one ${fmtDur(clefDur)} pass.`,
          whyChosen: "Scoring risk and ambiguity up front keeps small cheap models on routine questions while making sure medical, safety, or tricky prompts always earn verification.",
          metrics: [
            { label: "Safety risk", value: `${Math.round(sig.high_risk * 100)}%` },
            { label: "Missing details", value: `${Math.round(sig.irreducible_ambiguity * 100)}%` },
            { label: "Difficulty level", value: sig.complexity_choice.charAt(0).toUpperCase() + sig.complexity_choice.slice(1) },
            { label: "Time taken", value: fmtDur(clefDur) },
          ],
        };

    if (webCall || indirectBlocked || (gates.web_triggered && trace.plan === "P1_VOI_CLARIFY")) {
      const speculative = gates.web_triggered;
      const webStart = speculative ? s1End : routerEnd;
      const webEnd = webStart + Math.max(15, webDur);
      s2End = Math.max(s2End, webEnd);
      const cancelled = trace.plan === "P1_VOI_CLARIFY";
      const srcCount = webResults.length;

      s2Children.push({
        id: "s2-web",
        label: "Live web search",
        parentId: s2GroupId,
        start: webStart,
        end: webEnd,
        kind: "tool",
        status: indirectBlocked ? "error" : cancelled ? "cached" : "ok",
        detail: indirectBlocked ? "Blocked text" : cancelled ? "Cancelled" : `${srcCount} source${srcCount === 1 ? "" : "s"}`,
      });
      detailsById["s2-web"] = {
        id: "s2-web",
        stepGroup: "Stage 2 · Live Grounding",
        title: "Live Web Search & Safety Scan",
        badge: indirectBlocked ? "Blocked snippet" : cancelled ? "Discarded" : `${srcCount} live pages`,
        outcome: indirectBlocked ? "blocked" : cancelled ? "skipped" : "passed",
        durationLabel: fmtDur(webDur),
        whatHappened: indirectBlocked
          ? "Web search returned external snippets, and Prompt Guard caught hidden injection text inside one page before any model could read it."
          : cancelled
            ? "Speculative search ran while routing checked the prompt, then KAIRO discarded the results because asking for your missing details mattered first."
            : `${webProviderLabel} fetched ${srcCount} current web source${srcCount === 1 ? "" : "s"} ${speculative ? "in parallel with routing" : "right after routing"} and cleared every snippet through Prompt Guard.`,
        whyChosen: speculative
          ? "Running web search alongside the router hides external lookup latency, and scanning snippets keeps untrusted page content from steering the model."
          : "Fetching live pages anchors the answer in current sources rather than outdated model weights.",
        metrics: [
          { label: "Timing mode", value: speculative ? "Parallel with router" : "After router check" },
          { label: "Sources found", value: srcCount > 0 ? webResults.map((w) => w.title || "Web source").join(" · ") : "None" },
          { label: "Search fee", value: webCall ? `$${webCall.equiv_usd.toFixed(5)}` : "$0.00000" },
          { label: "Time taken", value: fmtDur(webDur) },
        ],
      };
    }

    if (kbHits.length > 0) {
      const kbStart = routerEnd;
      const kbEnd = kbStart + 6;
      s2End = Math.max(s2End, kbEnd);
      s2Children.push({
        id: "s2-kb",
        label: "Local guides (KB)",
        parentId: s2GroupId,
        start: kbStart,
        end: kbEnd,
        kind: "io",
        status: "ok",
        detail: `${kbHits.length} guide${kbHits.length === 1 ? "" : "s"}`,
      });
      detailsById["s2-kb"] = {
        id: "s2-kb",
        stepGroup: "Stage 2 · Local Knowledge Base",
        title: "Verified Local Guide Lookup",
        badge: `${kbHits.length} matched`,
        outcome: "passed",
        durationLabel: "~4 ms",
        whatHappened: `Hybrid keyword and semantic vector search scanned your local SQLite store and pulled ${kbHits.length} relevant guide${kbHits.length === 1 ? "" : "s"} (${kbHits.map((k) => k.title).join(", ")}).`,
        whyChosen: "Your saved knowledge base holds exact safety dosing and internal policy facts that generic cloud models frequently paraphrase inaccurately.",
        metrics: [
          { label: "Matched guides", value: kbHits.map((k) => k.title).join(", ") },
          { label: "Lookup cost", value: "$0.00000 (local)" },
        ],
      };
    }

    if (hasCalc) {
      const calcEnd = routerEnd + 4;
      s2End = Math.max(s2End, calcEnd);
      s2Children.push({
        id: "s2-calc",
        label: "Local math tool",
        parentId: s2GroupId,
        start: s1End,
        end: calcEnd,
        kind: "tool",
        status: "ok",
        detail: "Exact calc",
      });
      detailsById["s2-calc"] = {
        id: "s2-calc",
        stepGroup: "Stage 2 · Deterministic Tools",
        title: "Exact Calculator & Unit Conversion",
        badge: "Deterministic",
        outcome: "passed",
        durationLabel: "1 ms",
        whatHappened: "Local Python math and unit converters solved the exact numerical expressions on CPU and handed the verified figures to the answering model.",
        whyChosen: "Offloading math to a real calculator stops language models from making subtle rounding or arithmetic mistakes.",
        metrics: [
          { label: "Computed output", value: JSON.stringify(calcHits) !== "[]" ? JSON.stringify(calcHits) : "Exact unit conversion" },
        ],
      };
    }

    if (trace.image_sent_kb > 0) {
      const compressSpans = (trace.spans || []).filter(
        (s) => s.component === "media" && s.operation === "compress_vlm"
      );
      const hasSpan = compressSpans.length > 0;
      const imgDurMs = hasSpan
        ? Math.max(...compressSpans.map((s) => (typeof s.duration_ms === "number" ? s.duration_ms : 0)))
        : 0;
      const cacheHitCount = compressSpans.filter((s) => s.attributes?.cache_hit === true).length;
      const allCached = hasSpan && cacheHitCount === compressSpans.length;
      const someCached = cacheHitCount > 0 && !allCached;
      const allPassthrough =
        hasSpan && compressSpans.every((s) => s.attributes?.passthrough === true);
      const prepClasses = Array.from(
        new Set(
          compressSpans
            .map((s) => s.attributes?.prep_class)
            .filter((v): v is string => typeof v === "string" && v.length > 0)
        )
      );
      const codecs = Array.from(
        new Set(
          compressSpans
            .map((s) => {
              const c = s.attributes?.codec;
              if (typeof c !== "string" || !c) return "";
              const q = s.attributes?.quality;
              return typeof q === "number" ? `${c.toUpperCase()} q=${q}` : c.toUpperCase();
            })
            .filter((v) => v.length > 0)
        )
      );

      const durationLabel = hasSpan
        ? allCached
          ? `${fmtMs(imgDurMs)} (cached)`
          : someCached
            ? `${fmtMs(imgDurMs)} (${cacheHitCount}/${compressSpans.length} cached)`
            : allPassthrough
              ? `${fmtMs(imgDurMs)} (passthrough)`
              : fmtMs(imgDurMs)
        : "< 10 ms";

      const imgEnd = Math.max(s2End, s1End + (hasSpan ? Math.max(2, imgDurMs) : 8));
      s2End = imgEnd;
      const imgMetrics: StageDetailMetric[] = [
        { label: "Size change", value: `${trace.image_raw_kb} KB -> ${trace.image_sent_kb} KB` },
      ];
      if (prepClasses.length > 0) {
        imgMetrics.push({ label: "Prep class", value: prepClasses.join(", ") });
      }
      if (codecs.length > 0) {
        imgMetrics.push({ label: "Codec", value: codecs.join(", ") });
      }
      if (allCached) {
        imgMetrics.push({ label: "Cache", value: "Hit (pre-warmed)", highlight: "good" });
      } else if (someCached) {
        imgMetrics.push({
          label: "Cache",
          value: `${cacheHitCount}/${compressSpans.length} hit`,
          highlight: "good",
        });
      } else if (allPassthrough) {
        imgMetrics.push({ label: "Mode", value: "Passthrough (no re-encode)", highlight: "good" });
      }

      s2Children.push({
        id: "s2-img",
        label: "Image prep",
        parentId: s2GroupId,
        start: s1End,
        end: imgEnd,
        kind: "io",
        status: "ok",
        displayDur: durationLabel,
        detail: allCached
          ? "Cached"
          : allPassthrough
            ? "Passthrough"
            : trace.image_kb_saved > 0
              ? `Saved ${trace.image_kb_saved} KB`
              : `${trace.image_sent_kb} KB`,
      });
      detailsById["s2-img"] = {
        id: "s2-img",
        stepGroup: "Stage 2 · Vision Optimizer",
        title: "Adaptive Image Compression",
        badge: allCached ? `${trace.image_sent_kb} KB cached` : `${trace.image_sent_kb} KB sent`,
        outcome: "passed",
        durationLabel,
        whatHappened: allCached
          ? `Served pre-warmed ${trace.image_sent_kb} KB payload from the VLM cache (originally ${trace.image_raw_kb} KB) in ${fmtMs(imgDurMs)}.`
          : `Resized your image locally from ${trace.image_raw_kb} KB down to ${trace.image_sent_kb} KB, preserving sharp detail tuned for ${trace.plan === "P_VISION_LARGE" ? "small-print text and labels" : "general object recognition"}.`,
        whyChosen: allCached
          ? "Pre-warming the VLM image variant at upload time eliminates repeat decode/encode work on the inference critical path."
          : "Trimming bloated upload pixels speeds up vision inference and saves token cost while keeping text legible.",
        metrics: imgMetrics,
      };
    }

    spans.push({
      id: s2GroupId,
      label: "2. Intent & research",
      start: s1End,
      end: s2End,
      kind: "agent",
      status: indirectBlocked ? "error" : routerOutcome === "warning" ? "warn" : "ok",
      detail: indirectBlocked ? "Blocked" : webCall ? "Route + Web" : kbHits.length > 0 ? "Route + KB" : "Analyzed",
    });
    detailsById[s2GroupId] = {
      id: s2GroupId,
      stepGroup: "Stage 2 · Planning & Grounding",
      title: "Intent Analysis, Search & Context",
      badge: getPlanLabel(trace.plan),
      outcome: routerOutcome,
      durationLabel: fmtDur(s2End - s1End),
      whatHappened: `KAIRO evaluated risk, ambiguity, and tool signals in parallel with any queued lookups, settling on the "${getPlanLabel(trace.plan)}" plan in ${fmtDur(s2End - s1End)}.`,
      whyChosen: "Gathering routing decisions and external evidence together prevents each tool from adding extra delay before generation starts.",
      metrics: [
        { label: "Selected strategy", value: getPlanLabel(trace.plan) },
        { label: "Latency target", value: `<= ${(trace.sla_ms / 1000).toFixed(1)}s` },
        { label: "Stage time", value: fmtDur(s2End - s1End) },
      ],
    };
    spans.push(...s2Children);
  }

  if (indirectBlocked || trace.plan === "P_STOP_INCOHERENT" || trace.plan === "P_STOP_MISSING_CAMERA") {
    const haltEnd = Math.max(s2End + 6, trace.wall_ms);
    spans.push({
      id: "s-halt",
      label: indirectBlocked ? "3. Stopped at safety scan" : "3. Helpful pause",
      start: s2End,
      end: haltEnd,
      kind: "io",
      status: indirectBlocked ? "error" : "warn",
      detail: "0 AI calls",
    });
    detailsById["s-halt"] = {
      id: "s-halt",
      stepGroup: "Stage 3 · Early Exit",
      title: indirectBlocked ? "Blocked Untrusted Context" : "Paused Before Generation",
      badge: "0 answer models called",
      outcome: indirectBlocked ? "blocked" : "warning",
      durationLabel: fmtDur(haltEnd - s2End),
      whatHappened: indirectBlocked
        ? "External web text carried hidden instructions aimed at steering the LLM, so KAIRO stopped before sending it."
        : "KAIRO exited early because required audio or camera input was missing or unreadable.",
      whyChosen: "Stopping early avoids passing corrupted context into an AI model or returning confident guesses on missing sensory input.",
      metrics: [{ label: "Total time", value: fmtDur(trace.wall_ms) }],
    };

    const nar = buildNarrative(trace);
    return {
      runLabel: getPlanLabel(trace.plan),
      modelSummary: "Early stop · 0 AI calls",
      headline: nar.headline,
      narrative: nar.narrative,
      narrativeOutcome: nar.outcome,
      spans,
      totalMs: Math.max(trace.wall_ms, haltEnd),
      defaultSelectedId: "s-halt",
      orderedSteps: buildOrderedSteps(spans),
      detailsById,
    };
  }

  // -----------------------------------------------------------------------
  // Stage 3: Generating & Cross-Checking the Answer
  // -----------------------------------------------------------------------
  const llmCalls = trace.calls.filter((c) => isLlmProvider(c.provider));
  const primaryCall =
    llmCalls.find((c) => c.role === "primary_hedge" && c.ok) ||
    llmCalls.find((c) => c.role === "primary" || c.role === "primary_hedge");
  const verifierCall = llmCalls.find((c) => c.role === "verifier");
  const adjudicatorCall = llmCalls.find((c) => c.role === "adjudicator" || c.role === "escalated");

  const s3Start = s2End;
  let s3End = s3Start;

  if (trace.verified && (primaryCall || verifierCall)) {
    const pDur = Math.max(10, primaryCall?.wall_ms ?? 0);
    const vDur = Math.max(10, verifierCall?.wall_ms ?? 0);
    const adjDur = Math.max(0, adjudicatorCall?.wall_ms ?? 0);
    const hedgeWaitMs =
      trace.hedged && primaryCall
        ? Math.max(0, Math.round(trace.wall_ms - 6 - (s3Start + pDur + adjDur)))
        : 0;
    const pStart = s3Start + hedgeWaitMs;
    const parEnd = Math.max(pStart + pDur, s3Start + vDur);
    s3End = parEnd + adjDur;

    const verifyStatus = trace.cross_family_agree === false || trace.hedged || adjudicatorCall ? "warn" : "ok";
    spans.push({
      id: "s3",
      label: "3. Answer & verify",
      start: s3Start,
      end: s3End,
      kind: "agent",
      status: verifyStatus,
      detail: trace.cross_family_agree ? "Agreed" : "Resolved",
    });
    detailsById["s3"] = {
      id: "s3",
      stepGroup: "Stage 3 · Dual Verification",
      title: "Two Independent Models Ran Side by Side",
      badge: trace.cross_family_agree ? "Agreed cleanly" : "Difference resolved",
      outcome: trace.cross_family_agree ? "passed" : "warning",
      durationLabel: fmtDur(s3End - s3Start),
      whatHappened: trace.hedged
        ? "KAIRO started both a deep reasoning model and an independent auditor in parallel. When the first model stalled past its timeout, the backup racer took over while the auditor finished checking facts."
        : "One model drafted the complete reply from verified sources while a separate model family ran an independent check at the exact same time.",
      whyChosen: "Running two distinct model families side by side catches dosing or factual errors without doubling how long you wait for a verified answer.",
      metrics: [
        { label: "Model agreement", value: trace.cross_family_agree ? "Consistent across both models" : "Discrepancy resolved" },
        { label: "Stage time", value: fmtDur(s3End - s3Start) },
      ],
    };

    if (hedgeWaitMs >= 80) {
      spans.push({
        id: "s3-wait",
        label: "Primary wait (slow)",
        parentId: "s3",
        start: s3Start,
        end: s3Start + hedgeWaitMs,
        kind: "model",
        status: "cached",
        detail: "Hedged",
      });
      detailsById["s3-wait"] = {
        id: "s3-wait",
        stepGroup: "Stage 3 · Tail-Latency Protection",
        title: "Slow Primary Timed Out, Backup Launched",
        badge: "Hedge triggered",
        outcome: "warning",
        durationLabel: fmtDur(hedgeWaitMs),
        whatHappened: `The initial primary call waited ${fmtDur(hedgeWaitMs)} without completing, so KAIRO automatically launched our faster backup model to race it to completion.`,
        whyChosen: "Racing a fast backup prevents occasional upstream slowdowns from pushing answers past the 2-second SLA.",
        metrics: [{ label: "Wait before backup", value: fmtDur(hedgeWaitMs) }],
      };
    }

    if (primaryCall) {
      const pEnd = pStart + pDur;
      const pTok = primaryCall.prompt_tokens + primaryCall.completion_tokens;
      spans.push({
        id: "s3-primary",
        label: `${trace.hedged ? "Backup" : "Primary"} · ${timelineModel(primaryCall.model)}`,
        parentId: "s3",
        start: pStart,
        end: pEnd,
        kind: "model",
        status: trace.hedged ? "warn" : primaryCall.ok ? "ok" : "error",
        tokens: pTok,
        attempt: trace.hedged ? 2 : 1,
        detail: trace.hedged ? "Backup won" : "Drafted",
      });
      detailsById["s3-primary"] = buildModelDetail(
        primaryCall,
        "Stage 3 · Primary Responder",
        trace.hedged
          ? `${shortModel(primaryCall.model)} won the tail-hedge race in ${fmtDur(primaryCall.wall_ms)} after the first attempt ran long, producing the full grounded answer.`
          : `${shortModel(primaryCall.model)} synthesized the main user-facing answer in ${fmtDur(primaryCall.wall_ms)} using your attached sources and safety rules.`,
        trace.hedged
          ? "Using a backup race keeps latency predictable even when the primary model spikes."
          : "Selected to give strong reasoning depth while staying inside the parallel verification budget."
      );
    }

    if (verifierCall) {
      const vEnd = s3Start + vDur;
      const vTok = verifierCall.prompt_tokens + verifierCall.completion_tokens;
      spans.push({
        id: "s3-verifier",
        label: `Auditor · ${timelineModel(verifierCall.model)}`,
        parentId: "s3",
        start: s3Start,
        end: vEnd,
        kind: "model",
        status: trace.cross_family_agree ? "ok" : "warn",
        tokens: vTok,
        detail: trace.cross_family_agree ? "Agreed" : "Disagreed",
      });
      detailsById["s3-verifier"] = {
        id: "s3-verifier",
        stepGroup: "Stage 3 · Independent Audit",
        title: `Audited by ${friendlyModelDesc(verifierCall.model)}`,
        badge: trace.cross_family_agree ? "Agreed" : "Caught difference",
        outcome: trace.cross_family_agree ? "passed" : "warning",
        durationLabel: fmtDur(verifierCall.wall_ms),
        whatHappened: `${shortModel(verifierCall.model)} solved the core safety and factual question from scratch in ${fmtDur(verifierCall.wall_ms)}, without seeing the primary draft.`,
        whyChosen: "Blind cross-checking with a different model family avoids sycophancy, where one model blindly agrees with another's mistake.",
        metrics: [
          { label: "Audit model", value: friendlyModelDesc(verifierCall.model) },
          { label: "Audit verdict", value: trace.cross_family_agree ? "Matches primary draft" : "Triggered safe merge" },
          { label: "Tokens / time", value: `${vTok} tokens · ${fmtDur(verifierCall.wall_ms)}` },
        ],
      };
    }

    if (adjudicatorCall) {
      const adjEnd = s3End;
      spans.push({
        id: "s3-adj",
        label: `Merge · ${timelineModel(adjudicatorCall.model)}`,
        parentId: "s3",
        start: parEnd,
        end: adjEnd,
        kind: "model",
        status: "warn",
        tokens: adjudicatorCall.prompt_tokens + adjudicatorCall.completion_tokens,
        attempt: 2,
        detail: "Merged",
      });
      detailsById["s3-adj"] = buildModelDetail(
        adjudicatorCall,
        "Stage 3 · Final Reconciler",
        `${shortModel(adjudicatorCall.model)} reviewed both drafts alongside verified guides in ${fmtDur(adjudicatorCall.wall_ms)} and wrote one consistent final reply.`,
        "Reconciling small model differences up front keeps contradictory advice out of high-risk answers."
      );
    }
  } else if (primaryCall) {
    const pDur = Math.max(10, primaryCall.wall_ms);
    const pEnd = s3Start + pDur;
    const pTok = primaryCall.prompt_tokens + primaryCall.completion_tokens;

    if (adjudicatorCall) {
      const escDur = Math.max(10, adjudicatorCall.wall_ms);
      s3End = pEnd + escDur;
      spans.push({
        id: "s3",
        label: "3. Answer & upgrade",
        start: s3Start,
        end: s3End,
        kind: "agent",
        status: "warn",
        detail: "Upgraded",
      });
      detailsById["s3"] = {
        id: "s3",
        stepGroup: "Stage 3 · Automatic Upgrade",
        title: "Generated Draft & Upgraded Tier",
        badge: "Upgraded",
        outcome: "warning",
        durationLabel: fmtDur(s3End - s3Start),
        whatHappened: "After the first pass looked too uncertain or hit a token limit, KAIRO escalated to a second pass within the remaining time budget.",
        whyChosen: "Catching weak drafts right away stops half-finished or uncertain answers from reaching the chat screen.",
        metrics: [{ label: "Total generation time", value: fmtDur(s3End - s3Start) }],
      };

      spans.push({
        id: "s3-primary",
        label: `Initial · ${timelineModel(primaryCall.model)}`,
        parentId: "s3",
        start: s3Start,
        end: pEnd,
        kind: "model",
        status: primaryCall.ok ? "ok" : "error",
        tokens: pTok,
        detail: primaryCall.ok ? "Drafted" : "Failed",
      });
      detailsById["s3-primary"] = buildModelDetail(
        primaryCall,
        "Stage 3 · Initial Attempt",
        `${shortModel(primaryCall.model)} wrote the first draft in ${fmtDur(primaryCall.wall_ms)} before the quality check escalated it.`,
        "Starting with the faster tier saves time on normal prompts while leaving room to upgrade when confidence dips."
      );

      spans.push({
        id: "s3-adj",
        label: `Upgrade · ${timelineModel(adjudicatorCall.model)}`,
        parentId: "s3",
        start: pEnd,
        end: s3End,
        kind: "model",
        status: "warn",
        tokens: adjudicatorCall.prompt_tokens + adjudicatorCall.completion_tokens,
        attempt: 2,
        detail: "Final reply",
      });
      detailsById["s3-adj"] = buildModelDetail(
        adjudicatorCall,
        "Stage 3 · Upgraded Pass",
        `${shortModel(adjudicatorCall.model)} replaced the uncertain draft in ${fmtDur(adjudicatorCall.wall_ms)} using full context.`,
        "Re-running cleanly without the weak draft stops the stronger model from anchoring onto an earlier mistake."
      );
    } else {
      const singleHedgeWait = trace.hedged
        ? Math.max(0, Math.round(trace.wall_ms - 6 - (s3Start + pDur)))
        : 0;
      const singleStart = s3Start + singleHedgeWait;
      s3End = singleStart + pDur;
      if (singleHedgeWait >= 80) {
        spans.push({
          id: "s3-wait",
          label: "3a. Primary wait",
          start: s3Start,
          end: singleStart,
          kind: "model",
          status: "cached",
          detail: "Timed out",
        });
        detailsById["s3-wait"] = {
          id: "s3-wait",
          stepGroup: "Stage 3 · Tail-Latency Protection",
          title: "Primary Model Stalled, Backup Won",
          badge: "Hedge triggered",
          outcome: "warning",
          durationLabel: fmtDur(singleHedgeWait),
          whatHappened: `After waiting ${fmtDur(singleHedgeWait)} for the first call to answer, KAIRO fired a faster backup call in parallel.`,
          whyChosen: "Backup racing shields you from occasional slow upstream model queues.",
          metrics: [{ label: "Wait before backup", value: fmtDur(singleHedgeWait) }],
        };
      }
      const singleDetail =
        trace.plan === "P1_VOI_CLARIFY"
          ? "Clarified"
          : trace.hedged
            ? "Backup won"
            : trace.citations.length > 0
              ? "Synthesized"
              : "Answered";

      spans.push({
        id: "s3-primary",
        label: `3. ${timelineModel(primaryCall.model)}`,
        start: singleStart,
        end: s3End,
        kind: "model",
        status: trace.hedged ? "warn" : primaryCall.ok ? "ok" : "error",
        tokens: pTok,
        attempt: trace.hedged ? 2 : 1,
        detail: singleDetail,
      });
      detailsById["s3-primary"] = buildModelDetail(
        primaryCall,
        "Stage 3 · Answer Generation",
        trace.plan === "P1_VOI_CLARIFY"
          ? `${shortModel(primaryCall.model)} wrote a short clarifying question asking for the missing piece before calculating.`
          : trace.hedged
            ? `${shortModel(primaryCall.model)} responded first via KAIRO's backup hedge in ${fmtDur(primaryCall.wall_ms)}.`
            : trace.citations.length > 0
              ? `${shortModel(primaryCall.model)} synthesized the reply in ${fmtDur(primaryCall.wall_ms)} directly from your ${trace.citations.length} matched source${trace.citations.length === 1 ? "" : "s"}.`
              : `${shortModel(primaryCall.model)} generated the final answer in ${fmtDur(primaryCall.wall_ms)} (${pTok} tokens).`,
        trace.plan === "P1_VOI_CLARIFY"
          ? "Asking takes one quick turn and prevents building a whole answer on a wrong guess."
          : `Matched ${shortModel(primaryCall.model)} to this question's complexity so you get an accurate reply quickly and cheaply.`
      );
    }
  }

  // -----------------------------------------------------------------------
  // Stage 4: Confidence Check & Delivery
  // -----------------------------------------------------------------------
  const conf = trace.confidence;
  const relPct = Math.round(conf.calibrated * 100);
  const thrPct = Math.round(conf.threshold * 100);
  const cleared = !trace.abstained && conf.calibrated >= conf.threshold;
  const checkOutcome: HumanOutcome = trace.abstained ? "blocked" : cleared ? "passed" : "warning";
  const finalTail = Math.max(12, Math.round(Math.max(trace.wall_ms, s3End) * 0.025));
  const totalMs = Math.max(trace.wall_ms, s3End + finalTail);

  const positiveDrivers = Object.entries(conf.contributions || {})
    .filter(([, delta]) => delta > 0.02)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3)
    .map(([k]) => HUMAN_CONTRIB_REASONS[k] || k);

  const s4Status = trace.abstained ? "error" : cleared ? "ok" : "warn";
  const s4Detail = trace.abstained ? "Held back" : `${relPct}% sure`;
  const checkStart = Math.min(s3End, Math.max(0, totalMs - Math.max(12, totalMs * 0.02)));

  spans.push({
    id: "s4-check",
    label: "4. Quality check",
    start: checkStart,
    end: totalMs,
    kind: "io",
    status: s4Status,
    detail: s4Detail,
    displayDur: "< 1 ms",
  });
  detailsById["s4-check"] = {
    id: "s4-check",
    stepGroup: "Stage 4 · Final Quality Gate",
    title: "Reliability & Delivery Check",
    badge: trace.abstained ? `Held back (< ${thrPct}%)` : cleared ? `Cleared ${thrPct}% bar` : `Delivered (< ${thrPct}% bar)`,
    outcome: checkOutcome,
    durationLabel: "< 1 ms",
    whatHappened: trace.abstained
      ? `KAIRO scored final confidence at ${relPct}%, below the ${thrPct}% bar set for this risk level. Rather than showing an unverified reply, it returned a safe caution.`
      : cleared
        ? `Final checks scored reliability at ${relPct}%, passing the ${thrPct}% acceptance bar for this risk level in under 1 ms.`
        : `Reliability landed at ${relPct}% (just shy of the ${thrPct}% target), so KAIRO delivered the best grounded draft available inside the latency limit.`,
    whyChosen: positiveDrivers.length > 0
      ? `A final check right before delivery stops formatting glitches, tool mismatches, or empty replies from slipping through. Here confidence held up because ${positiveDrivers.join(", and ")}.`
      : "Checking grounding, answer completeness, and provider errors right before display keeps low-quality responses out of the chat.",
    metrics: [
      { label: "Reliability score", value: `${relPct}% (needed >= ${thrPct}%)`, highlight: trace.abstained ? "bad" : undefined },
      { label: "Total response time", value: `${fmtDur(trace.wall_ms)}${trace.under_sla ? " · Under 2s goal" : " · Over 2s goal"}` },
      { label: "Total estimated cost", value: `$${trace.cost.total_equiv_usd.toFixed(5)}` },
    ],
  };

  const nar = buildNarrative(trace);
  const defaultSelectedId =
    spans.find((s) => s.id === "s3") ? "s3" : spans.find((s) => s.id === "s3-primary") ? "s3-primary" : "s4-check";
  const primaryModelLabel = primaryCall ? shortModel(primaryCall.model) : "No LLM";
  const modelSummary = verifierCall
    ? `${primaryModelLabel} + ${shortModel(verifierCall.model)}`
    : primaryModelLabel;

  return {
    runLabel: getPlanLabel(trace.plan),
    modelSummary,
    headline: nar.headline,
    narrative: nar.narrative,
    narrativeOutcome: nar.outcome,
    spans,
    totalMs,
    defaultSelectedId,
    orderedSteps: buildOrderedSteps(spans),
    detailsById,
  };
}

function buildModelDetail(
  call: CallTelemetry,
  stepGroup: string,
  whatHappened: string,
  whyChosen: string
): HumanSpanDetail {
  const totalTok = call.prompt_tokens + call.completion_tokens;
  return {
    id: `call-${call.role}`,
    stepGroup,
    title: friendlyModelDesc(call.model),
    badge: !call.ok ? "Call failed" : "Completed",
    outcome: !call.ok ? "blocked" : "passed",
    durationLabel: fmtDur(call.wall_ms),
    whatHappened: call.ok ? whatHappened : `The upstream model returned an error: ${call.error || "request failed"}.`,
    whyChosen,
    metrics: [
      { label: "AI model", value: friendlyModelDesc(call.model) },
      { label: "Tokens", value: `${totalTok} total (${call.prompt_tokens} in / ${call.completion_tokens} out)` },
      { label: "Model latency", value: fmtDur(call.wall_ms), highlight: call.ok ? undefined : "bad" },
      { label: "Compute cost", value: `$${call.equiv_usd.toFixed(5)}` },
    ],
  };
}
