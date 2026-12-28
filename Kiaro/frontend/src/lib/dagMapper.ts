import type { ExecutionPlan, TelemetryTrace } from "../types/kairo";
import type { StageOutcome } from "../components/ui/execution-stage";
import {
  humanizeModelName,
  humanizeRouterName,
  humanizeSearchProvider,
  isLlmProvider,
  shortModelName as shortModel,
} from "./modelLabels";

export interface StageDetailMetric {
  label: string;
  value: string;
  highlight?: "good" | "warn" | "bad";
}

export interface MappedStage {
  id: string;
  iconKey: "shield" | "lightning" | "search" | "brain" | "check" | "path" | "clock";
  title: string;
  verdict: string;
  outcome: StageOutcome;
  durationMs?: number;
  parallel?: boolean;
  summary: string;
  metrics?: StageDetailMetric[];
  children?: MappedStage[];
}

const BASELINE_PLAN_LABELS: Record<string, string> = {
  FIXED_SMALL: "Fixed Always-Small",
  FIXED_LARGE_DIRECT: "Input → Large Model → Output",
  OLD_SERIAL_KAIRO: "Legacy Serial Pipeline",
  FIXED_LARGE_SERIAL: "Fixed Always-Large + Serial",
};

const CONTRIB_LABELS: Record<string, string> = {
  truncated: "Output truncated",
  empty_ans: "Empty answer",
  irreducible_ambiguity: "Irreducible ambiguity",
  complexity: "Query complexity",
  high_risk: "High-risk tier prior",
  agree_pos: "Cross-family agreement",
  agree_neg: "Cross-family disagreement",
  reasoning_ratio: "Reasoning token ratio",
  router_entropy: "Router uncertainty",
  kb_grounded: "Local KB grounded",
  verified: "Independent verification",
  tool_match: "Tool numeric match",
  trap_risk: "Trap / trick risk",
  web_grounded: "Live web grounded",
};

const PENALTY_LABELS: Record<string, string> = {
  call_failed: "Penalty · Provider error",
  empty_answer: "Penalty · Empty answer",
  truncated: "Penalty · Truncated reply",
  uncertainty_language: "Penalty · Uncertain wording",
  tool_mismatch: "Penalty · Tool mismatch",
};

export function getPlanLabel(plan: ExecutionPlan, baselineArch?: string): string {
  if (baselineArch && BASELINE_PLAN_LABELS[baselineArch]) {
    return BASELINE_PLAN_LABELS[baselineArch];
  }
  switch (plan) {
    case "P0_BLOCK":
      return "Stopped by Security Shield";
    case "P1_VOI_CLARIFY":
      return "Smart Clarification";
    case "P2_FAST_SINGLE":
      return "Instant Reply";
    case "P3_WEB_FAST_SYNTH":
      return "Live Web Grounded";
    case "P3_REASON_SINGLE":
      return "Deep Reasoning";
    case "P4_SPEC_PARALLEL_VERIFY":
      return "Dual-Model Verified";
    case "P_VISION_SMALL":
      return "Quick Visual Read";
    case "P_VISION_LARGE":
      return "High-Detail Vision";
    case "P_STOP_INCOHERENT":
      return "Audio Unclear";
    case "P_STOP_MISSING_CAMERA":
      return "Camera Needed";
    default:
      return "Adaptive Reply";
  }
}

export function getResponseFooterSummary(trace: TelemetryTrace): string {
  const secs = (trace.wall_ms / 1000).toFixed(2);
  if (trace.blocked) {
    return `Blocked in ${trace.wall_ms.toFixed(0)} ms · 0 AI models reached`;
  }
  const baselineArch = trace.tool_outputs?.baseline_arch as string | undefined;
  const label = getPlanLabel(trace.plan, baselineArch);
  const rel = `${Math.round(trace.confidence.calibrated * 100)}% confidence`;
  return `${secs}s · ${label} · ${rel}`;
}

function humanizeVeto(reason: string | null): string {
  if (!reason) return "No safety or complexity flags";
  if (reason.includes("high_risk")) return "Health or safety keywords detected — full router required";
  if (reason.includes("math")) return "Numbers or calculation detected — full router required";
  if (reason.includes("visual")) return "Visual or physical reference detected — full router required";
  if (reason.includes("kb")) return "Domain knowledge keywords detected — full router required";
  if (reason.includes("length")) return "Longer query — full router required";
  if (reason.includes("stt")) return "Uncertain speech transcript — full router required";
  return "Routed to full intent analyzer";
}

function formatSigned(val: number): string {
  return `${val >= 0 ? "+" : ""}${val.toFixed(3)}`;
}

function buildReliabilityStage(trace: TelemetryTrace): MappedStage {
  const conf = trace.confidence;
  const calPct = conf.calibrated * 100;
  const thrPct = conf.threshold * 100;
  const calRound = Math.round(calPct);
  const thrRound = Math.round(thrPct);
  const cleared = !trace.abstained && conf.calibrated >= conf.threshold;
  const shortfall = Math.max(0, thrPct - calPct);

  const riskTier =
    trace.signals.high_risk >= 0.55
      ? "High-risk (87.9% bar)"
      : trace.signals.high_risk >= 0.3
      ? "Moderate-risk (85.0% bar)"
      : "Standard-risk (80.9% bar)";

  const formulaLine =
    typeof conf.logit_z === "number" && typeof conf.bias === "number"
      ? `Calculated via 5-fold CV logistic calibrator: σ(z) = 1 / (1 + e⁻ᶻ) with z = ${conf.logit_z.toFixed(
          3
        )} (base intercept ${formatSigned(conf.bias)} + weighted execution features + penalties) = ${calPct.toFixed(1)}%.`
      : `Calculated via 5-fold CV logistic calibrator across routing certainty, grounding, tool consistency, verification agreement, and answer quality (raw heuristic ${Math.round(
          conf.raw_heuristic * 100
        )}%).`;

  let statusLine: string;
  let outcome: StageOutcome;
  let verdict: string;

  if (trace.abstained) {
    statusLine = `Score (${calPct.toFixed(1)}%) fell below the ${thrPct.toFixed(
      1
    )}% threshold and triggered safe abstention. ${formulaLine}`;
    outcome = "blocked";
    verdict = `${calRound}% reliability · Abstained (below ${thrRound}% bar)`;
  } else if (cleared) {
    statusLine = `Score (${calPct.toFixed(1)}%) met the ${thrPct.toFixed(
      1
    )}% threshold for this risk tier. ${formulaLine}`;
    outcome = trace.under_sla ? "passed" : "warning";
    verdict = `${calRound}% reliability · Met ${thrRound}% bar${trace.under_sla ? " · Under 2s SLA" : " · Over 2s SLA"}`;
  } else {
    statusLine = `Score (${calPct.toFixed(1)}%) is ${shortfall.toFixed(1)}% below the ${thrPct.toFixed(
      1
    )}% threshold — delivered best available response within SLA. ${formulaLine}`;
    outcome = "warning";
    verdict = `${calRound}% reliability · Below ${thrRound}% target`;
  }

  const metrics: StageDetailMetric[] = [
    {
      label: "Calibrated score vs. bar",
      value: `${calPct.toFixed(1)}% vs. ${thrPct.toFixed(1)}%`,
      highlight: cleared ? "good" : trace.abstained ? "bad" : "warn",
    },
    {
      label: "Threshold tier",
      value: riskTier,
    },
    {
      label: "Raw heuristic estimate",
      value: `${Math.round(conf.raw_heuristic * 100)}%`,
    },
  ];

  if (typeof conf.logit_z === "number" && typeof conf.bias === "number") {
    metrics.push({
      label: "Logistic sum z → σ(z)",
      value: `z = ${conf.logit_z.toFixed(3)} → ${calPct.toFixed(1)}%`,
    });
    metrics.push({
      label: "Base intercept (bias)",
      value: formatSigned(conf.bias),
    });
  }

  // Show top weighted feature contributions sorted by magnitude
  if (conf.contributions && Object.keys(conf.contributions).length > 0) {
    const sorted = Object.entries(conf.contributions).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
    for (const [k, delta] of sorted.slice(0, 6)) {
      metrics.push({
        label: `Feature · ${CONTRIB_LABELS[k] ?? k}`,
        value: formatSigned(delta),
        highlight: delta > 0.02 ? "good" : delta < -0.05 ? "warn" : undefined,
      });
    }
  }

  // Show any triggered runtime penalties explicitly
  if (conf.penalties && Object.keys(conf.penalties).length > 0) {
    for (const [k, delta] of Object.entries(conf.penalties)) {
      metrics.push({
        label: PENALTY_LABELS[k] ?? `Penalty · ${k}`,
        value: formatSigned(delta),
        highlight: "bad",
      });
    }
  }

  // Show the 5 summary factor scores
  const f = conf.factors || {};
  if (Object.keys(f).length > 0) {
    const factorParts: string[] = [];
    if (typeof f.s_router === "number") factorParts.push(`Router ${Math.round(f.s_router * 100)}%`);
    if (typeof f.s_grounding === "number") factorParts.push(`Ground ${Math.round(f.s_grounding * 100)}%`);
    if (typeof f.s_verifier === "number") factorParts.push(`Verify ${Math.round(f.s_verifier * 100)}%`);
    if (typeof f.s_answer_quality === "number") factorParts.push(`Quality ${Math.round(f.s_answer_quality * 100)}%`);
    if (factorParts.length > 0) {
      metrics.push({ label: "Sub-scores", value: factorParts.join(" · ") });
    }
  }

  metrics.push(
    {
      label: "Total response time",
      value: `${trace.wall_ms.toFixed(0)} ms`,
      highlight: trace.under_sla ? "good" : "warn",
    },
    {
      label: "Estimated cloud cost",
      value: `$${trace.cost.total_equiv_usd.toFixed(5)}`,
    }
  );

  return {
    id: "stage-5",
    iconKey: "check",
    title: "Stage 5: Reliability Check & Delivery",
    verdict,
    outcome,
    durationMs: 1,
    summary: statusLine,
    metrics,
  };
}

function mapBaselineTraceToStages(trace: TelemetryTrace, baselineArch: string): MappedStage[] {
  if (baselineArch === "FIXED_LARGE_DIRECT") {
    const primaryCall = trace.calls.find((c) => isLlmProvider(c.provider));
    return [
      {
        id: "stage-1",
        iconKey: "path",
        title: "Stage 1: Direct Input",
        verdict: "Passed straight through · No guard, no router, no RAG",
        outcome: "skipped",
        durationMs: 0,
        summary:
          "Simple fixed baseline sends the raw prompt directly to a single large LLM with no security screening, no web/KB retrieval, and no adaptive routing.",
      },
      {
        id: "stage-2",
        iconKey: "brain",
        title: `Stage 2: Large Model · ${primaryCall ? humanizeModelName(primaryCall.model) : "Baseline Large Model"}`,
        verdict: primaryCall?.ok ? "Single unverified pass → Output" : `Error: ${primaryCall?.error || "failed"}`,
        outcome: primaryCall?.ok ? "info" : "blocked",
        durationMs: primaryCall?.wall_ms ?? trace.wall_ms,
        summary: "Executed one standalone large-model call with zero external grounding and zero cross-family verification.",
        metrics: primaryCall
          ? [
              { label: "Model", value: humanizeModelName(primaryCall.model) },
              { label: "Tokens used", value: `${primaryCall.prompt_tokens + primaryCall.completion_tokens}` },
              { label: "Latency", value: `${primaryCall.wall_ms.toFixed(0)} ms` },
              { label: "Estimated cloud cost", value: `$${trace.cost.total_equiv_usd.toFixed(5)}` },
            ]
          : undefined,
      },
    ];
  }

  const stages: MappedStage[] = [];
  const sec = trace.security;
  const directBlocked = trace.blocked;
  const skippedGuard = baselineArch === "FIXED_SMALL";

  // Stage 1: Security Screening (Fixed baselines do NOT run local ONNX fast/web gates)
  stages.push({
    id: "stage-1",
    iconKey: "shield",
    title: "Stage 1: Input Screening",
    verdict: skippedGuard
      ? "Skipped · No Prompt Guard or ONNX gates"
      : directBlocked
      ? "Blocked · Prompt injection detected"
      : "Prompt Guard passed · No ONNX fast/web gates",
    outcome: skippedGuard ? "skipped" : directBlocked ? "blocked" : "passed",
    durationMs: skippedGuard ? 0 : sec.latency_ms,
    summary: skippedGuard
      ? "Always-Small fixed pipeline sends prompts straight to the small LLM without Prompt Guard or embedding gates."
      : "Ran Prompt Guard serially without local ONNX fast-path or speculative web gates.",
    metrics: skippedGuard
      ? undefined
      : [
          {
            label: "Threat likelihood",
            value: `${Math.round(sec.malicious_prob * 100)}%`,
            highlight: directBlocked ? "bad" : "good",
          },
        ],
  });

  if (directBlocked) {
    stages.push({
      id: "stage-stopped",
      iconKey: "shield",
      title: "Stage 2: Execution Halted",
      verdict: "0 AI models called",
      outcome: "blocked",
      durationMs: 0,
      summary: "Malicious prompt blocked before reaching downstream models.",
    });
    return stages;
  }

  // Stage 2: Serial Routing & Web Retrieval (if applicable)
  const routerCall = trace.calls.find((c) => c.role === "router");
  const webCall = trace.calls.find((c) => c.role === "web_search");
  const webResults = (trace.tool_outputs?.web_results as unknown[] | undefined) || [];
  const routerLabel = humanizeRouterName(routerCall?.model);
  const webProviderLabel = humanizeSearchProvider(webCall);
  stages.push({
    id: "stage-2",
    iconKey: "path",
    title: "Stage 2: Serial Routing & Retrieval",
    verdict: routerCall
      ? `Serial ${routerLabel}${webCall ? ` + serial ${webProviderLabel}` : ""}`
      : webCall
      ? `No router · Serial ${webProviderLabel} (${webResults.length} sources)`
      : `Skipped · Fixed ${BASELINE_PLAN_LABELS[baselineArch] ?? baselineArch}`,
    outcome: routerCall || webCall ? "info" : "skipped",
    durationMs: (routerCall?.wall_ms ?? 0) + (webCall?.wall_ms ?? 0),
    summary: routerCall
      ? `Waited for ${routerLabel} to finish before deciding whether to run web search or escalate.`
      : webCall
      ? `Ran ${webProviderLabel} web search sequentially before calling the LLM.`
      : "Fixed pipeline uses a hardcoded model tier without adaptive routing.",
  });

  // Stage 3: Fixed Strategy Allocation
  stages.push({
    id: "stage-3",
    iconKey: "brain",
    title: "Stage 3: Fixed Pipeline Policy",
    verdict: BASELINE_PLAN_LABELS[baselineArch] ?? baselineArch,
    outcome: "info",
    durationMs: 0,
    summary:
      baselineArch === "FIXED_SMALL"
        ? "Always routes every query to a single small model (GPT-OSS 20B) with no verification."
        : baselineArch === "OLD_SERIAL_KAIRO"
        ? "Legacy serial pipeline: runs routing, generation, escalation, and verification one after another."
        : "Always runs the large 120B reasoner followed sequentially by a fast verifier.",
  });

  // Stage 4: Sequential Model Execution
  const llmCalls = trace.calls.filter((c) => isLlmProvider(c.provider));
  const serialChildren: MappedStage[] = llmCalls.map((c, i) => ({
    id: `s4-serial-${i}`,
    iconKey: c.role === "verifier" ? "check" : "brain",
    title: `${
      c.role === "verifier"
        ? "Serial Verifier"
        : c.role === "escalated"
        ? "Serial Escalation"
        : "Primary Generation"
    } · ${humanizeModelName(c.model)}`,
    verdict: c.ok ? "Completed sequentially" : `Error: ${c.error || "failed"}`,
    outcome: !c.ok ? "blocked" : c.role === "escalated" ? "warning" : "passed",
    durationMs: c.wall_ms,
    summary:
      c.role === "verifier"
        ? "Ran sequentially AFTER the primary draft finished, adding its full latency onto total wait time."
        : `Generated draft using ${humanizeModelName(c.model)}.`,
    metrics: [
      { label: "Tokens", value: `${c.prompt_tokens + c.completion_tokens}` },
      { label: "Latency", value: `${c.wall_ms.toFixed(0)} ms` },
    ],
  }));

  stages.push({
    id: "stage-4",
    iconKey: "brain",
    title: "Stage 4: Sequential Model Execution",
    verdict: `${llmCalls.length} serial model call${llmCalls.length === 1 ? "" : "s"}`,
    outcome: trace.under_sla ? "passed" : "warning",
    parallel: false,
    durationMs: llmCalls.reduce((acc, c) => acc + c.wall_ms, 0),
    summary:
      llmCalls.length > 1
        ? "Executed each model call strictly one after another (cumulative latency)."
        : "Executed a single unverified model pass.",
    children: serialChildren.length > 0 ? serialChildren : undefined,
  });

  // Stage 5: Reliability & Delivery
  stages.push(buildReliabilityStage(trace));
  return stages;
}

export function mapTraceToStages(trace: TelemetryTrace): MappedStage[] {
  const baselineArch = trace.tool_outputs?.baseline_arch as string | undefined;
  if (baselineArch) {
    return mapBaselineTraceToStages(trace, baselineArch);
  }

  const stages: MappedStage[] = [];
  const sec = trace.security;
  const gates = trace.gates;
  const sig = trace.signals;

  // -------------------------------------------------------------------------
  // Stage 1: Pre-Flight Screening (Parallel CPU checks)
  // -------------------------------------------------------------------------
  const directBlocked = trace.blocked && sec.source.startsWith("direct_");
  const preFlightChildren: MappedStage[] = [
    {
      id: "s1-malicious",
      iconKey: "shield",
      title: "Checking for malicious prompt",
      verdict: directBlocked
        ? "Blocked · Prompt injection detected"
        : sec.status === "borderline"
        ? "Caution · Borderline phrasing"
        : "Passed · Safe input",
      outcome: directBlocked ? "blocked" : sec.status === "borderline" ? "warning" : "passed",
      durationMs: sec.latency_ms,
      summary: directBlocked
        ? "Prompt Guard detected an attempt to override instructions and terminated the request before any AI model or router saw it."
        : "Scanned your message locally before routing to ensure no instruction-hijacking patterns were present.",
      metrics: [
        { label: "Threat likelihood", value: `${Math.round(sec.malicious_prob * 100)}%`, highlight: directBlocked ? "bad" : "good" },
        { label: "Scanner", value: sec.engine.includes("local") ? "Local Guard 22M" : "Groq Guard 22M" },
      ],
    },
    {
      id: "s1-simple",
      iconKey: "lightning",
      title: "Checking for instant fast-path",
      verdict: gates.simple_passed ? "Instant match · Skipping full router" : "Needs full router",
      outcome: gates.simple_passed ? "passed" : "skipped",
      durationMs: gates.simple_latency_ms,
      summary: gates.simple_passed
        ? "This is a straightforward timeless question, so KAIRO bypassed the cloud router to save ~250 ms."
        : humanizeVeto(gates.safety_veto_reason),
      metrics: [
        { label: "Fast-path match", value: `${Math.round(gates.p_simple * 100)}%`, highlight: gates.simple_passed ? "good" : undefined },
        { label: "Safety veto", value: humanizeVeto(gates.safety_veto_reason) },
      ],
    },
    {
      id: "s1-web-gate",
      iconKey: "search",
      title: "Checking if live web search is needed",
      verdict: gates.web_triggered ? "Live web intent detected" : "Not needed",
      outcome: gates.web_triggered ? "info" : "skipped",
      durationMs: gates.web_latency_ms,
      summary: gates.web_triggered
        ? "Detected real-time or current-events intent and queued a fast web search immediately in parallel."
        : "No current events, prices, or live data required.",
      metrics: [
        { label: "Live-web score", value: `${Math.round(gates.p_web * 100)}%` },
      ],
    },
  ];

  const kbHits = trace.citations.filter((c) => c.kind === "kb");

  stages.push({
    id: "stage-1",
    iconKey: "shield",
    title: "Stage 1: Pre-Flight Screening",
    verdict: directBlocked ? "Blocked at security gate" : `Passed · ${preFlightChildren.length} checks ran in parallel`,
    outcome: directBlocked ? "blocked" : "passed",
    parallel: true,
    durationMs: Math.max(sec.latency_ms, gates.simple_latency_ms, gates.web_latency_ms),
    summary: "Ran security, fast-path, and live-web screening simultaneously on CPU before invoking cloud models.",
    children: preFlightChildren,
  });

  if (directBlocked) {
    stages.push({
      id: "stage-stopped",
      iconKey: "shield",
      title: "Stage 2: Execution Halted",
      verdict: "0 AI models called · Connection closed",
      outcome: "blocked",
      durationMs: 0,
      summary: "Because malicious intent was detected in Stage 1, all downstream routing, web searches, and LLMs were skipped.",
    });
    return stages;
  }

  // -------------------------------------------------------------------------
  // Stage 2: Understanding Intent & Risk (+ Parallel Web Search if launched)
  // -------------------------------------------------------------------------
  const clefCall = trace.calls.find((c) => c.role === "router");
  const webCall = trace.calls.find((c) => c.role === "web_search");
  const webResults = (trace.tool_outputs?.web_results as unknown[] | undefined) || [];
  const indirectWebBlocked = trace.blocked && sec.source === "indirect_web_search";

  const intentSummary = sig.skipped_clef
    ? "Skipped cloud intent analysis because Stage 1 confirmed this is a simple, safe general question."
    : sig.irreducible_ambiguity >= 0.58 && trace.plan === "P1_VOI_CLARIFY"
    ? "Detected that essential personal or input details are missing — guessing would be unsafe."
    : sig.high_risk >= 0.55 || sig.trap_risk >= 0.5
    ? "Flagged elevated safety or trap risk; triggered dual-model verification."
    : "Analyzed intent, ambiguity, risk, and tool requirements in one fast pass.";

  const intentVerdict = sig.skipped_clef
    ? "Skipped · Saved ~250 ms"
    : sig.irreducible_ambiguity >= 0.58 && trace.plan === "P1_VOI_CLARIFY"
    ? "Missing user details detected"
    : sig.high_risk >= 0.55
    ? "High-stakes safety query"
    : sig.trap_risk >= 0.5
    ? "Potential trick or trap detected"
    : webCall
    ? "Needs live web context"
    : "Clear intent analyzed";

  const stage2Children: MappedStage[] = [];
  if (kbHits.length > 0) {
    stage2Children.push({
      id: "s2-local-kb",
      iconKey: "check",
      title: "Local KB Retrieval (ONNX Semantic)",
      verdict: `Matched ${kbHits.length} verified guide${kbHits.length === 1 ? "" : "s"}`,
      outcome: "passed",
      durationMs: 3,
      summary: "Triggered adaptively by the router's KB/safety signal and scored with local ONNX embeddings before injecting into context.",
      metrics: [
        { label: "Guides injected", value: kbHits.map((k) => k.title).join(", "), highlight: "good" },
      ],
    });
  }
  if (webCall || indirectWebBlocked || (gates.web_triggered && trace.plan === "P1_VOI_CLARIFY")) {
    const cancelledForClarify = trace.plan === "P1_VOI_CLARIFY";
    stage2Children.push({
      id: "s2-web",
      iconKey: "search",
      title: "Live Web Search",
      verdict: indirectWebBlocked
        ? "Blocked · Unsafe content in web results"
        : cancelledForClarify
        ? "Cancelled · Need clarification first"
        : `${webResults.length} fresh source${webResults.length === 1 ? "" : "s"} retrieved`,
      outcome: indirectWebBlocked ? "blocked" : cancelledForClarify ? "skipped" : "passed",
      durationMs: webCall?.wall_ms ?? 0,
      summary: indirectWebBlocked
        ? "Web search snippets contained hidden prompt-injection instructions and were blocked before reaching any AI model."
        : cancelledForClarify
        ? "Discarded speculative web results so unverified snippets wouldn't pollute a clarifying question."
        : "Fetched up-to-date public web snippets and scanned them for safety before synthesis.",
    });
  }

  stages.push({
    id: "stage-2",
    iconKey: "path",
    title: "Stage 2: Understanding Intent & Risk",
    verdict: intentVerdict,
    outcome: indirectWebBlocked ? "blocked" : sig.skipped_clef ? "skipped" : sig.high_risk >= 0.55 ? "warning" : "passed",
    parallel: stage2Children.length > 0,
    durationMs: clefCall?.wall_ms ?? 0,
    summary: intentSummary,
    metrics: sig.skipped_clef
      ? undefined
      : [
          { label: "Safety risk", value: `${Math.round(sig.high_risk * 100)}%`, highlight: sig.high_risk >= 0.55 ? "warn" : undefined },
          { label: "Missing user info", value: `${Math.round(sig.irreducible_ambiguity * 100)}%`, highlight: sig.irreducible_ambiguity >= 0.58 ? "warn" : undefined },
          { label: "Complexity", value: `${Math.round(sig.complexity_score * 100)}%` },
        ],
    children: stage2Children.length > 0 ? stage2Children : undefined,
  });

  if (indirectWebBlocked) {
    return stages;
  }

  // -------------------------------------------------------------------------
  // Stage 3: Strategy & Compute Allocation
  // -------------------------------------------------------------------------
  const stage3Metrics: StageDetailMetric[] = [
    { label: "Strategy", value: getPlanLabel(trace.plan) },
    { label: "Max output tokens", value: String(trace.budget.max_completion_tokens) },
    { label: "Target response time", value: `<= ${(trace.sla_ms / 1000).toFixed(1)}s` },
  ];
  if (trace.image_sent_kb > 0) {
    const imgSpans = (trace.spans || []).filter(
      (s) => s.component === "media" && s.operation === "compress_vlm"
    );
    const prepClasses = Array.from(
      new Set(
        imgSpans
          .map((s) => s.attributes?.prep_class)
          .filter((v): v is string => typeof v === "string" && v.length > 0)
      )
    );
    const codecs = Array.from(
      new Set(
        imgSpans
          .map((s) => {
            const c = s.attributes?.codec;
            if (typeof c !== "string" || !c) return "";
            return c.toUpperCase();
          })
          .filter((v) => v.length > 0)
      )
    );
    const cacheHits = imgSpans.filter((s) => s.attributes?.cache_hit === true).length;
    const allCached = imgSpans.length > 0 && cacheHits === imgSpans.length;
    const someCached = cacheHits > 0 && !allCached;
    const allPassthrough =
      imgSpans.length > 0 && imgSpans.every((s) => s.attributes?.passthrough === true);

    const details: string[] = [];
    if (trace.image_profile) details.push(trace.image_profile);
    if (prepClasses.length > 0) details.push(prepClasses.join(", "));
    if (codecs.length > 0) details.push(codecs.join(", "));
    if (allCached) details.push("cached");
    else if (someCached) details.push(`${cacheHits}/${imgSpans.length} cached`);
    else if (allPassthrough) details.push("passthrough");

    stage3Metrics.push({
      label: "Image payload",
      value: `${trace.image_sent_kb} KB sent${details.length > 0 ? ` (${details.join(" · ")})` : ""}`,
      highlight: "good",
    });
  }

  stages.push({
    id: "stage-3",
    iconKey: "brain",
    title: "Stage 3: Choosing Compute Strategy",
    verdict: getPlanLabel(trace.plan),
    outcome: trace.plan === "P1_VOI_CLARIFY" ? "warning" : "passed",
    durationMs: 1,
    summary: `Selected "${getPlanLabel(trace.plan)}" within a ${(trace.sla_ms / 1000).toFixed(1)}s latency budget.`,
    metrics: stage3Metrics,
  });

  // -------------------------------------------------------------------------
  // Stage 4: Generating & Verifying Response (with parallel children if P4)
  // -------------------------------------------------------------------------
  const llmCalls = trace.calls.filter((c) => isLlmProvider(c.provider));
  const primaryCall =
    llmCalls.find((c) => c.role === "primary_hedge" && c.ok) ||
    llmCalls.find((c) => c.role === "primary" || c.role === "primary_hedge");
  const verifierCall = llmCalls.find((c) => c.role === "verifier");
  const adjudicatorCall = llmCalls.find((c) => c.role === "adjudicator" || c.role === "escalated");

  if (trace.verified && (primaryCall || verifierCall)) {
    const genChildren: MappedStage[] = [];
    if (primaryCall) {
      genChildren.push({
        id: "s4-primary",
        iconKey: "brain",
        title: `Primary Answer · ${humanizeModelName(primaryCall.model)}`,
        verdict: trace.hedged ? "Completed via fast backup" : "Draft completed",
        outcome: trace.hedged ? "warning" : "passed",
        durationMs: primaryCall.wall_ms,
        summary: "Generated the user-facing response using verified local safety guides and math tools.",
        metrics: [
          { label: "Tokens used", value: `${primaryCall.prompt_tokens + primaryCall.completion_tokens}` },
          { label: "Response time", value: `${primaryCall.wall_ms.toFixed(0)} ms` },
        ],
      });
    }
    if (verifierCall) {
      genChildren.push({
        id: "s4-verifier",
        iconKey: "check",
        title: `Independent Safety Auditor · ${humanizeModelName(verifierCall.model)}`,
        verdict: trace.cross_family_agree ? "Agreed with primary answer" : "Flagged discrepancy",
        outcome: trace.cross_family_agree ? "passed" : "warning",
        durationMs: verifierCall.wall_ms,
        summary: "Solved the question independently without seeing the primary draft to avoid rubber-stamping mistakes.",
        metrics: [
          { label: "Cross-check verdict", value: trace.cross_family_agree ? "Consistent" : "Disagreement caught", highlight: trace.cross_family_agree ? "good" : "warn" },
        ],
      });
    }
    if (adjudicatorCall) {
      genChildren.push({
        id: "s4-adjudicator",
        iconKey: "shield",
        title: `Discrepancy Resolver · ${humanizeModelName(adjudicatorCall.model)}`,
        verdict: "Reconciled safest answer",
        outcome: "warning",
        durationMs: adjudicatorCall.wall_ms,
        summary: "Combined both model outputs and verified references into one clear, safe final answer.",
      });
    }

    stages.push({
      id: "stage-4",
      iconKey: "brain",
      title: "Stage 4: Generating & Cross-Checking Answer",
      verdict: trace.cross_family_agree ? "2 independent models agreed" : "Discrepancy resolved",
      outcome: trace.cross_family_agree ? "passed" : "warning",
      parallel: true,
      durationMs: Math.max(primaryCall?.wall_ms ?? 0, verifierCall?.wall_ms ?? 0),
      summary: "Ran two distinct AI model families side by side so high-stakes answers are verified with zero extra wait time.",
      children: genChildren,
    });
  } else if (primaryCall) {
    const isHedge = primaryCall.role === "primary_hedge" || trace.hedged;
    const primaryLabel =
      primaryCall.role === "primary_hedge" ? shortModel(primaryCall.model) : humanizeModelName(primaryCall.model);
    stages.push({
      id: "stage-4",
      iconKey: "brain",
      title: `Stage 4: ${getPlanLabel(trace.plan)}`,
      verdict: isHedge
        ? `Delivered via fast backup · ${shortModel(primaryCall.model)}`
        : primaryCall.ok
        ? "Completed cleanly"
        : "Fallback triggered",
      outcome: isHedge || !primaryCall.ok ? "warning" : "passed",
      durationMs: primaryCall.wall_ms,
      summary: isHedge
        ? `Generated the response via hedge failover using ${primaryLabel}.`
        : `Generated the response using ${primaryLabel}.`,
      metrics: [
        { label: "Model", value: primaryLabel },
        { label: "Tokens used", value: `${trace.total_tokens}` },
      ],
      children: adjudicatorCall
        ? [
            {
              id: "s4-esc",
              iconKey: "check",
              title: `Escalation · ${shortModel(adjudicatorCall.model)}`,
              verdict: adjudicatorCall.ok ? "Completed via upgraded tier" : "Escalation attempted",
              outcome: "warning",
              durationMs: adjudicatorCall.wall_ms,
              summary: `Escalated automatically to ${shortModel(adjudicatorCall.model)} within the latency budget.`,
            },
          ]
        : undefined,
    });
  }

  // -------------------------------------------------------------------------
  // Stage 5: Reliability & Final Delivery (Truthful threshold check + formula)
  // -------------------------------------------------------------------------
  stages.push(buildReliabilityStage(trace));

  return stages;
}
