import { createRequestId, getSessionId, logClientEvent } from "../lib/logger";
import type {
  CompareAllResponse,
  CompareResponse,
  ConversationMessage,
  DagNodeState,
  HealthStatus,
  InputMode,
  MediaUploadResponse,
  PolicyMode,
  STTTelemetry,
  TelemetryTrace,
  TraceListItem,
  TraceSpan,
} from "../types/kairo";

export interface StreamCallbacks {
  onStage?: (stage: string) => void;
  onNode?: (node: DagNodeState) => void;
  onRouting?: (info: { plan: string; band: string; skipped_clef: boolean }) => void;
  onToken?: (delta: string) => void;
  onSecurityTerminated?: (info: { trace_id: string; source: string; malicious_prob: number; message: string }) => void;
  onFinal?: (trace: TelemetryTrace) => void;
}

function buildTraceHeaders(extra?: Record<string, string>, requestId?: string): { reqId: string; headers: Record<string, string> } {
  const reqId = requestId || createRequestId();
  return {
    reqId,
    headers: {
      "X-Request-ID": reqId,
      "X-Session-ID": getSessionId(),
      ...(extra || {}),
    },
  };
}

async function tracedFetch(url: string, init: RequestInit = {}, operation: string): Promise<{ res: Response; reqId: string; durationMs: number }> {
  const t0 = performance.now();
  const baseHeaders: Record<string, string> = {};
  if (init.headers) {
    if (init.headers instanceof Headers) {
      init.headers.forEach((v, k) => {
        baseHeaders[k] = v;
      });
    } else if (Array.isArray(init.headers)) {
      for (const [k, v] of init.headers) baseHeaders[k] = v;
    } else {
      Object.assign(baseHeaders, init.headers);
    }
  }
  const { reqId, headers } = buildTraceHeaders(baseHeaders);
  try {
    const res = await fetch(url, { ...init, headers });
    const durationMs = performance.now() - t0;
    const serverReqId = res.headers.get("X-Request-ID") || reqId;
    const traceId = res.headers.get("X-Trace-ID") || undefined;
    logClientEvent(
      res.ok ? "info" : "warn",
      "api.client",
      operation,
      { method: init.method || "GET", url, status: res.status },
      { request_id: serverReqId, trace_id: traceId, duration_ms: durationMs }
    );
    return { res, reqId: serverReqId, durationMs };
  } catch (err) {
    const durationMs = performance.now() - t0;
    if ((err as Error).name !== "AbortError") {
      logClientEvent(
        "error",
        "api.client",
        `${operation}.network_error`,
        { method: init.method || "GET", url, error: err instanceof Error ? err.message : String(err) },
        { request_id: reqId, duration_ms: durationMs }
      );
    }
    throw err;
  }
}

export async function fetchHealth(): Promise<HealthStatus> {
  const { res } = await tracedFetch("/api/v1/health", {}, "health");
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
  return res.json();
}

export function getMediaUrl(mediaId: string): string {
  return `/api/v1/media/${encodeURIComponent(mediaId)}`;
}

export async function uploadMedia(
  blob: Blob,
  filename = "frame.webp",
  options?: { ephemeral?: boolean }
): Promise<MediaUploadResponse> {
  const fd = new FormData();
  fd.append("file", blob, filename);
  if (options?.ephemeral) {
    fd.append("ephemeral", "true");
  }
  const { res } = await tracedFetch("/api/v1/media/upload", { method: "POST", body: fd }, "media.upload");
  if (!res.ok) throw new Error(`Media upload failed: ${res.status}`);
  return res.json();
}

export interface TranscribeAudioOptions {
  language?: string;
  hint?: string;
  signal?: AbortSignal;
}

export async function transcribeAudio(
  blob: Blob,
  options: TranscribeAudioOptions = {}
): Promise<{ text: string; stt: STTTelemetry }> {
  const mime = (blob.type || "audio/wav").toLowerCase();
  const ext = mime.includes("wav")
    ? "wav"
    : mime.includes("mp4") || mime.includes("m4a") || mime.includes("aac")
      ? "m4a"
      : mime.includes("ogg")
        ? "ogg"
        : mime.includes("flac")
          ? "flac"
          : "webm";

  const makeFormData = () => {
    const fd = new FormData();
    fd.append("file", blob, `speech.${ext}`);
    if (options.language) {
      fd.append("language", options.language);
    }
    if (options.hint) {
      fd.append("hint", options.hint.slice(0, 120));
    }
    return fd;
  };

  let lastError: Error | null = null;
  for (let attempt = 0; attempt < 2; attempt++) {
    if (options.signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }
    const ctrl = new AbortController();
    const onParentAbort = () => ctrl.abort();
    options.signal?.addEventListener("abort", onParentAbort, { once: true });
    const timeoutId = window.setTimeout(() => ctrl.abort(), 25_000);

    try {
      const { res, reqId } = await tracedFetch(
        "/api/v1/audio/transcribe",
        {
          method: "POST",
          body: makeFormData(),
          signal: ctrl.signal,
        },
        "audio.transcribe"
      );
      if (res.ok) {
        const body = (await res.json()) as { text: string; stt: STTTelemetry };
        logClientEvent(
          "info",
          "api.client",
          "audio.transcribe.result",
          {
            engine: body.stt?.engine,
            escalated: body.stt?.escalated,
            duration_s: body.stt?.duration_s,
            text_len: body.text?.length || 0,
            attempt: attempt + 1,
          },
          { request_id: reqId }
        );
        return body;
      }
      const detail = await res.text().catch(() => "");
      lastError = new Error(`STT failed (${res.status}): ${detail.slice(0, 140)}`);
      const retryable = res.status === 429 || res.status >= 500;
      if (!retryable || attempt === 1) {
        throw lastError;
      }
    } catch (err) {
      if (options.signal?.aborted) {
        throw err;
      }
      lastError = err instanceof Error ? err : new Error("Network error during transcription");
      if (attempt === 1) {
        throw lastError;
      }
    } finally {
      window.clearTimeout(timeoutId);
      options.signal?.removeEventListener("abort", onParentAbort);
    }

    await new Promise<void>((resolve) => window.setTimeout(resolve, 400));
  }

  throw lastError ?? new Error("STT failed");
}

export async function streamInfer(
  payload: {
    query: string;
    input_mode: InputMode;
    policy_mode: PolicyMode;
    media_id?: string | null;
    media_ids?: string[];
    recent_media_ids?: string[];
    history?: ConversationMessage[];
    has_captured_frame?: boolean;
    explicit_image_upload?: boolean;
    stt?: STTTelemetry | null;
  },
  callbacks: StreamCallbacks,
  signal?: AbortSignal
): Promise<TelemetryTrace | null> {
  const { res, reqId } = await tracedFetch(
    "/api/v1/infer/stream",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    },
    "infer.stream"
  );
  if (!res.ok || !res.body) {
    throw new Error(`Stream failed: ${res.status}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalTrace: TelemetryTrace | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIdx = buffer.indexOf("\n\n");
    while (sepIdx !== -1) {
      const rawEvent = buffer.slice(0, sepIdx);
      buffer = buffer.slice(sepIdx + 2);
      let eventName = "message";
      let dataStr = "";
      for (const line of rawEvent.split("\n")) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
      }
      if (dataStr) {
        const parsed = JSON.parse(dataStr);
        if (eventName === "stage_update") callbacks.onStage?.(parsed.stage);
        else if (eventName === "node_state") callbacks.onNode?.(parsed);
        else if (eventName === "token_delta") {
          if (typeof parsed.delta === "string" && parsed.delta) {
            callbacks.onToken?.(parsed.delta);
          }
        } else if (eventName === "routing_decision") {
          logClientEvent("info", "sse", "routing_decision", parsed, { request_id: reqId });
          callbacks.onRouting?.(parsed);
        } else if (eventName === "security_terminated") {
          logClientEvent("warn", "sse", "security_terminated", { source: parsed.source, malicious_prob: parsed.malicious_prob }, { request_id: reqId, trace_id: parsed.trace_id });
          callbacks.onSecurityTerminated?.(parsed);
        } else if (eventName === "final_response") {
          finalTrace = parsed as TelemetryTrace;
          logClientEvent(
            "info",
            "sse",
            "final_response",
            { plan: finalTrace.plan, wall_ms: finalTrace.wall_ms, under_sla: finalTrace.under_sla, router_model: finalTrace.router_model },
            { request_id: finalTrace.request_id || reqId, trace_id: finalTrace.trace_id, duration_ms: finalTrace.wall_ms }
          );
          callbacks.onFinal?.(finalTrace);
        }
      }
      sepIdx = buffer.indexOf("\n\n");
    }
  }
  return finalTrace;
}

export async function runCompare(
  query: string,
  baseline: "FIXED_SMALL" | "FIXED_LARGE_DIRECT" | "FIXED_LARGE_SERIAL" | "OLD_SERIAL_KAIRO",
  policy_mode: PolicyMode
): Promise<CompareResponse> {
  const { res } = await tracedFetch(
    "/api/v1/compare",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, baseline, policy_mode }),
    },
    "compare.single"
  );
  if (!res.ok) throw new Error(`Compare failed: ${res.status}`);
  return res.json();
}

export async function runCompareAll(
  query: string,
  policy_mode: PolicyMode
): Promise<CompareAllResponse> {
  const { res } = await tracedFetch(
    "/api/v1/compare/all",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, policy_mode }),
    },
    "compare.all"
  );
  if (!res.ok) throw new Error(`Compare all failed: ${res.status}`);
  return res.json();
}

export async function fetchTraces(): Promise<TraceListItem[]> {
  const { res } = await tracedFetch("/api/v1/traces", {}, "traces.list");
  if (!res.ok) throw new Error(`Traces fetch failed: ${res.status}`);
  const body = await res.json();
  return body.traces || [];
}

export async function fetchTraceById(traceId: string): Promise<TelemetryTrace> {
  const { res } = await tracedFetch(`/api/v1/traces/${traceId}`, {}, "traces.get");
  if (!res.ok) throw new Error(`Trace fetch failed: ${res.status}`);
  return res.json();
}

export async function fetchTraceSpans(traceId: string): Promise<TraceSpan[]> {
  const { res } = await tracedFetch(`/api/v1/traces/${traceId}/spans`, {}, "traces.spans");
  if (!res.ok) throw new Error(`Trace spans fetch failed: ${res.status}`);
  const body = await res.json();
  return body.spans || [];
}

export async function fetchLiveBaseline(params?: {
  environment?: string;
  run_tag?: string;
  router_model?: string;
}): Promise<Record<string, unknown>> {
  const qs = new URLSearchParams();
  if (params?.environment) qs.set("environment", params.environment);
  if (params?.run_tag) qs.set("run_tag", params.run_tag);
  if (params?.router_model) qs.set("router_model", params.router_model);
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  const { res } = await tracedFetch(`/api/v1/telemetry/baseline${suffix}`, {}, "telemetry.baseline");
  if (!res.ok) throw new Error(`Baseline fetch failed: ${res.status}`);
  return res.json();
}

export async function fetchBenchmarksReport(): Promise<Record<string, unknown>> {
  const { res } = await tracedFetch("/api/v1/benchmarks/report", {}, "benchmarks.report");
  if (!res.ok) throw new Error(`Benchmarks fetch failed: ${res.status}`);
  return res.json();
}

export interface MiniBenchmarkCase {
  expected_plan: string;
  purpose: string;
  query: string;
  answer: string;
  actual_plan: string;
  trace_id?: string;
  wall_ms: number;
  under_sla: boolean;
  llm_calls: number;
  skipped_clef: boolean;
  verified: boolean;
  escalated: boolean;
  blocked: boolean;
  calibrated_conf: number;
  total_equiv_usd: number;
  total_tokens: number;
  stop_reason: string;
  citations: string[];
  calls: Array<{ role: string; model: string; wall_ms: number; ok: boolean }>;
}

export async function runMiniBenchmark(): Promise<{
  cases: MiniBenchmarkCase[];
  under_sla_pct: number;
  avg_ms: number;
}> {
  const { res } = await tracedFetch("/api/v1/benchmarks/run", { method: "POST" }, "benchmarks.run");
  if (!res.ok) throw new Error(`Mini benchmark failed: ${res.status}`);
  return res.json();
}
