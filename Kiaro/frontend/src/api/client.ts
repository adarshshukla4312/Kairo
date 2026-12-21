import type {
  CompareAllResponse,
  CompareResponse,
  DagNodeState,
  HealthStatus,
  InputMode,
  PolicyMode,
  STTTelemetry,
  TelemetryTrace,
  TraceListItem,
} from "../types/kairo";

export interface StreamCallbacks {
  onStage?: (stage: string) => void;
  onNode?: (node: DagNodeState) => void;
  onRouting?: (info: { plan: string; band: string; skipped_clef: boolean }) => void;
  onSecurityTerminated?: (info: { trace_id: string; source: string; malicious_prob: number; message: string }) => void;
  onFinal?: (trace: TelemetryTrace) => void;
}

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch("/api/v1/health");
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
  return res.json();
}

export async function uploadMedia(blob: Blob, filename = "frame.webp"): Promise<{ media_id: string; raw_kb: number }> {
  const fd = new FormData();
  fd.append("file", blob, filename);
  const res = await fetch("/api/v1/media/upload", { method: "POST", body: fd });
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
      const res = await fetch("/api/v1/audio/transcribe", {
        method: "POST",
        body: makeFormData(),
        signal: ctrl.signal,
      });
      if (res.ok) {
        return await res.json();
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
    has_captured_frame?: boolean;
    explicit_image_upload?: boolean;
    stt?: STTTelemetry | null;
  },
  callbacks: StreamCallbacks,
  signal?: AbortSignal
): Promise<TelemetryTrace | null> {
  const res = await fetch("/api/v1/infer/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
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
        else if (eventName === "routing_decision") callbacks.onRouting?.(parsed);
        else if (eventName === "security_terminated") callbacks.onSecurityTerminated?.(parsed);
        else if (eventName === "final_response") {
          finalTrace = parsed as TelemetryTrace;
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
  const res = await fetch("/api/v1/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, baseline, policy_mode }),
  });
  if (!res.ok) throw new Error(`Compare failed: ${res.status}`);
  return res.json();
}

export async function runCompareAll(
  query: string,
  policy_mode: PolicyMode
): Promise<CompareAllResponse> {
  const res = await fetch("/api/v1/compare/all", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, policy_mode }),
  });
  if (!res.ok) throw new Error(`Compare all failed: ${res.status}`);
  return res.json();
}

export async function fetchTraces(): Promise<TraceListItem[]> {
  const res = await fetch("/api/v1/traces");
  if (!res.ok) throw new Error(`Traces fetch failed: ${res.status}`);
  const body = await res.json();
  return body.traces || [];
}

export async function fetchTraceById(traceId: string): Promise<TelemetryTrace> {
  const res = await fetch(`/api/v1/traces/${traceId}`);
  if (!res.ok) throw new Error(`Trace fetch failed: ${res.status}`);
  return res.json();
}

export async function fetchBenchmarksReport(): Promise<Record<string, unknown>> {
  const res = await fetch("/api/v1/benchmarks/report");
  if (!res.ok) throw new Error(`Benchmarks fetch failed: ${res.status}`);
  return res.json();
}

export interface MiniBenchmarkCase {
  expected_plan: string;
  purpose: string;
  query: string;
  answer: string;
  actual_plan: string;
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
  const res = await fetch("/api/v1/benchmarks/run", { method: "POST" });
  if (!res.ok) throw new Error(`Mini benchmark failed: ${res.status}`);
  return res.json();
}
