/**
 * Real-time Deepgram Nova-3 WebSocket caption client for KAIRO.
 *
 * Receives mono Float32 PCM frames directly from VoiceCaptureController so it
 * NEVER opens a second getUserMedia stream or AudioContext (safe on mobile Safari).
 * Buffers up to ~1.5 s of audio while the WebSocket handshakes so initial syllables
 * are never dropped.
 */

export interface LiveTranscriptUpdate {
  finalText: string;
  interimText: string;
  fullText: string;
}

export type LiveTranscriberStatus = "connecting" | "live" | "unavailable";

export interface LiveTranscriberOptions {
  language: "en" | "auto";
  onTranscript: (update: LiveTranscriptUpdate) => void;
  onStatus?: (status: LiveTranscriberStatus) => void;
}

const TARGET_SAMPLE_RATE = 16_000;
const MAX_PENDING_BYTES = TARGET_SAMPLE_RATE * 2 * 1.5; // ~1.5 s of 16 kHz Int16 PCM

function downsampleToInt16(
  input: Float32Array,
  inputRate: number,
  outputRate: number
): ArrayBuffer {
  if (inputRate <= outputRate || inputRate <= 0) {
    const buf = new ArrayBuffer(input.length * 2);
    const out = new Int16Array(buf);
    for (let i = 0; i < input.length; i++) {
      const s = Math.max(-1, Math.min(1, input[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return buf;
  }

  const ratio = inputRate / outputRate;
  const outLength = Math.max(1, Math.floor(input.length / ratio));
  const buf = new ArrayBuffer(outLength * 2);
  const result = new Int16Array(buf);
  let offsetResult = 0;
  let offsetBuffer = 0;

  while (offsetResult < outLength) {
    const nextOffsetBuffer = Math.min(input.length, Math.round((offsetResult + 1) * ratio));
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer; i++) {
      accum += input[i];
      count++;
    }
    const sample = count > 0 ? Math.max(-1, Math.min(1, accum / count)) : 0;
    result[offsetResult] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }

  return buf;
}

function joinParts(parts: string[], interim: string): LiveTranscriptUpdate {
  const finalText = parts.join(" ").replace(/\s+/g, " ").trim();
  const interimText = interim.replace(/\s+/g, " ").trim();
  const fullText = [finalText, interimText].filter(Boolean).join(" ").trim();
  return { finalText, interimText, fullText };
}

function buildStreamUrl(language: "en" | "auto"): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const params = new URLSearchParams({
    sample_rate: String(TARGET_SAMPLE_RATE),
    language,
  });
  return `${proto}//${window.location.host}/api/v1/audio/stream?${params.toString()}`;
}

export class KairoLiveTranscriber {
  private ws: WebSocket | null = null;
  private stopped = false;
  private isReady = false;
  private finalizedParts: string[] = [];
  private interimText = "";
  private pendingFrames: ArrayBuffer[] = [];
  private pendingBytes = 0;
  private onTranscript: ((update: LiveTranscriptUpdate) => void) | null = null;
  private onStatus: ((status: LiveTranscriberStatus) => void) | null = null;

  public start(options: LiveTranscriberOptions): void {
    this.stop();
    if (typeof window === "undefined" || typeof WebSocket === "undefined") {
      options.onStatus?.("unavailable");
      return;
    }
    this.stopped = false;
    this.isReady = false;
    this.finalizedParts = [];
    this.interimText = "";
    this.pendingFrames = [];
    this.pendingBytes = 0;
    this.onTranscript = options.onTranscript;
    this.onStatus = options.onStatus ?? null;
    this.onStatus?.("connecting");

    try {
      const ws = new WebSocket(buildStreamUrl(options.language));
      ws.binaryType = "arraybuffer";
      this.ws = ws;

      ws.onmessage = (event: MessageEvent) => {
        if (this.stopped || typeof event.data !== "string") return;
        try {
          const msg = JSON.parse(event.data) as {
            type?: string;
            text?: string;
            is_final?: boolean;
          };
          if (msg.type === "ready") {
            this.isReady = true;
            this.onStatus?.("live");
            this.flushPending();
          } else if (msg.type === "transcript") {
            const chunk = (msg.text ?? "").trim();
            if (msg.is_final) {
              if (chunk) this.finalizedParts = [...this.finalizedParts, chunk];
              this.interimText = "";
            } else {
              this.interimText = chunk;
            }
            this.onTranscript?.(joinParts(this.finalizedParts, this.interimText));
          } else if (msg.type === "error") {
            this.onStatus?.("unavailable");
          }
        } catch {
          // ignore malformed frame
        }
      };

      ws.onerror = () => {
        if (!this.stopped) this.onStatus?.("unavailable");
      };

      ws.onclose = () => {
        if (!this.stopped && !this.isReady) {
          this.onStatus?.("unavailable");
        }
      };
    } catch {
      this.onStatus?.("unavailable");
    }
  }

  public pushFloatSamples(samples: Float32Array, inputSampleRate: number): void {
    if (this.stopped || !samples || samples.length === 0) return;
    const pcm = downsampleToInt16(samples, inputSampleRate, TARGET_SAMPLE_RATE);
    if (pcm.byteLength === 0) return;

    if (this.ws && this.ws.readyState === WebSocket.OPEN && this.isReady) {
      this.ws.send(pcm);
      return;
    }

    // Buffer early syllables while WS handshake finishes
    this.pendingFrames.push(pcm);
    this.pendingBytes += pcm.byteLength;
    while (this.pendingBytes > MAX_PENDING_BYTES && this.pendingFrames.length > 0) {
      const dropped = this.pendingFrames.shift();
      if (dropped) this.pendingBytes -= dropped.byteLength;
    }
  }

  public getFullText(): string {
    return joinParts(this.finalizedParts, this.interimText).fullText;
  }

  private flushPending(): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    while (this.pendingFrames.length > 0) {
      const frame = this.pendingFrames.shift();
      if (frame) {
        this.pendingBytes -= frame.byteLength;
        this.ws.send(frame);
      }
    }
    this.pendingBytes = 0;
  }

  public stop(): void {
    this.stopped = true;
    this.isReady = false;
    this.pendingFrames = [];
    this.pendingBytes = 0;
    const ws = this.ws;
    this.ws = null;
    if (ws) {
      try {
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "CloseStream" }));
        }
        ws.close();
      } catch {
        // ignore close errors
      }
    }
  }
}
