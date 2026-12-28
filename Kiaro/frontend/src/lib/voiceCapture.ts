/**
 * High-accuracy client-side voice capture & DSP engine for KAIRO STT.
 *
 * Design principles:
 * - Exclusive getUserMedia ownership (never runs concurrent webkitSpeechRecognition, avoiding iOS/Android mic lockout).
 * - AudioWorklet primary capture -> pure 16 kHz mono 16-bit PCM WAV (accepted by Deepgram Nova-3 & Groq Whisper)
 *   with zero fragmented-MP4/Opus demuxer bugs or end-frame clipping), with automatic MediaRecorder fallback.
 * - Client-side DSP: DC removal + 80 Hz high-pass filter, linear anti-aliased resample to 16 kHz, adaptive noise-floor
 *   silence trimming with generous phoneme pads (240 ms pre / 300 ms post), and soft RMS normalization to -18 dBFS.
 * - Zero React re-renders per frame: 5-band speech spectrum writes directly into a caller-supplied MutableRefObject.
 * - Adaptive hands-free VAD auto-stop for Tap-to-Talk, plus 200 ms tail grace for Hold-to-Speak so final syllables
 *   are never cut off on release.
 */
import type { MutableRefObject } from "react";
import { logClientEvent } from "./logger";

export const TARGET_STT_SAMPLE_RATE = 16_000;
export const MAX_CAPTURE_MS = 45_000;

export type CaptureTriggerMode = "handsfree" | "hold";
export type SpeechPhase = "waiting" | "speaking" | "quiet_nudge";
export type AutoStopReason = "silence" | "timeout_silent" | "max_duration";

export interface ProcessedSpeechResult {
  samples: Float32Array;
  hadSpeech: boolean;
  peakRms: number;
  durationS: number;
  speechRatio: number;
}

export interface VoiceCaptureResult {
  blob: Blob;
  mime: string;
  durationS: number;
  hadSpeech: boolean;
  peakRms: number;
  speechRatio: number;
  captureKind: "pcm_wav" | "media_recorder";
}

export interface VoiceCaptureStartOptions {
  triggerMode: CaptureTriggerMode;
  isVideo?: boolean;
  existingStream?: MediaStream | null;
  audioBandsRef: MutableRefObject<number[]>;
  onPcmFrame?: (samples: Float32Array, sampleRate: number) => void;
  onSpeechPhase?: (phase: SpeechPhase) => void;
  onAutoStop?: (reason: AutoStopReason) => void;
  onError?: (message: string) => void;
}

/* -------------------------------------------------------------------------- */
/* Pure DSP & WAV Encoding Helpers (zero DOM dependencies, unit-testable)     */
/* -------------------------------------------------------------------------- */

function boxcarSmooth(samples: Float32Array, windowSize: number): Float32Array {
  const n = samples.length;
  if (windowSize <= 1 || n <= 2) return samples.slice();
  let w = Math.min(windowSize, n);
  if (w % 2 === 0) w = Math.max(1, w - 1);
  const half = Math.floor(w / 2);
  const out = new Float32Array(n);
  let sum = 0;
  for (let i = -half; i <= half; i++) {
    const idx = i < 0 ? 0 : i >= n ? n - 1 : i;
    sum += samples[idx];
  }
  out[0] = sum / w;
  for (let i = 1; i < n; i++) {
    const removeIdx = i - half - 1;
    const addIdx = i + half;
    const removeVal = samples[removeIdx < 0 ? 0 : removeIdx];
    const addVal = samples[addIdx >= n ? n - 1 : addIdx];
    sum += addVal - removeVal;
    out[i] = sum / w;
  }
  return out;
}

/** Remove DC offset and attenuate sub-85 Hz wind/handling rumble (-12 dB/oct cascaded 2-pole HPF). */
export function highPassAndRemoveDc(samples: Float32Array, sampleRate = TARGET_STT_SAMPLE_RATE): Float32Array {
  const n = samples.length;
  if (n === 0) return new Float32Array(0);
  let mean = 0;
  for (let i = 0; i < n; i++) mean += samples[i];
  mean /= n;

  const stage1 = new Float32Array(n);
  if (n < 4) {
    for (let i = 0; i < n; i++) stage1[i] = samples[i] - mean;
    return stage1;
  }

  // Cascaded 2-stage RC high-pass at ~85 Hz (-12 dB/octave rumble/wind rejection, flat across speech formants)
  const rc = 1 / (2 * Math.PI * 85);
  const dt = 1 / Math.max(4000, sampleRate);
  const alpha = rc / (rc + dt);

  let prevX = samples[0] - mean;
  let prevY = 0;
  stage1[0] = 0;
  for (let i = 1; i < n; i++) {
    const x = samples[i] - mean;
    const y = alpha * (prevY + x - prevX);
    stage1[i] = y;
    prevX = x;
    prevY = y;
  }

  const out = new Float32Array(n);
  prevX = stage1[0];
  prevY = 0;
  out[0] = 0;
  for (let i = 1; i < n; i++) {
    const x = stage1[i];
    const y = alpha * (prevY + x - prevX);
    out[i] = y;
    prevX = x;
    prevY = y;
  }
  return out;
}

/** Resample mono Float32 PCM to target rate (16 kHz) with light anti-aliasing on downsampling. */
export function resampleLinear(
  samples: Float32Array,
  fromRate: number,
  toRate = TARGET_STT_SAMPLE_RATE
): Float32Array {
  const n = samples.length;
  if (n === 0) return new Float32Array(0);
  if (fromRate === toRate || n < 2) return samples.slice();

  let src = samples;
  if (fromRate > toRate * 1.4) {
    const ratio = Math.round(fromRate / toRate);
    if (ratio >= 2) {
      src = boxcarSmooth(samples, ratio);
    }
  }

  const dstLen = Math.max(1, Math.round(n * (toRate / fromRate)));
  const out = new Float32Array(dstLen);
  if (dstLen === 1) {
    out[0] = src[0];
    return out;
  }
  const scale = (n - 1) / (dstLen - 1);
  for (let i = 0; i < dstLen; i++) {
    const pos = i * scale;
    const lo = Math.floor(pos);
    const hi = Math.min(n - 1, lo + 1);
    const frac = pos - lo;
    out[i] = src[lo] + (src[hi] - src[lo]) * frac;
  }
  return out;
}

/**
 * Adaptive noise-floor silence trim + soft RMS loudness normalization (-18 dBFS target).
 * Keeps 240 ms leading pad and 300 ms trailing pad so initial/final consonants are never clipped.
 */
export function trimSilenceAndNormalize(
  samples: Float32Array,
  sampleRate = TARGET_STT_SAMPLE_RATE
): ProcessedSpeechResult {
  const n = samples.length;
  if (n === 0) {
    return { samples: new Float32Array(0), hadSpeech: false, peakRms: 0, durationS: 0, speechRatio: 0 };
  }

  const frameLen = Math.max(1, Math.round(sampleRate * 0.02)); // 20 ms
  const nFrames = Math.max(1, Math.floor(n / frameLen));
  const frameRms = new Float32Array(nFrames);

  let peakRms = 0;
  for (let f = 0; f < nFrames; f++) {
    const start = f * frameLen;
    const end = Math.min(n, start + frameLen);
    let sq = 0;
    for (let i = start; i < end; i++) {
      const v = samples[i];
      sq += v * v;
    }
    const rms = Math.sqrt(sq / Math.max(1, end - start));
    frameRms[f] = rms;
    if (rms > peakRms) peakRms = rms;
  }

  // 15th percentile RMS estimates ambient room noise floor
  const sorted = Array.from(frameRms).sort((a, b) => a - b);
  const p15Idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.15));
  const noiseFloor = sorted[p15Idx] ?? 0;

  let thresh = Math.max(0.0065, noiseFloor * 2.4);
  const activeIndices: number[] = [];
  for (let f = 0; f < nFrames; f++) {
    if (frameRms[f] >= thresh) activeIndices.push(f);
  }

  // Quiet-room fallback for very soft speech (-28 dBFS)
  if (activeIndices.length === 0 && peakRms >= 0.0028 && peakRms > noiseFloor * 2.2) {
    thresh = Math.max(0.0022, noiseFloor * 1.9, peakRms * 0.25);
    for (let f = 0; f < nFrames; f++) {
      if (frameRms[f] >= thresh) activeIndices.push(f);
    }
  }

  const totalDurationS = n / sampleRate;
  if (peakRms < 0.0025 || activeIndices.length === 0) {
    return {
      samples: new Float32Array(0),
      hadSpeech: false,
      peakRms,
      durationS: totalDurationS,
      speechRatio: 0,
    };
  }

  const speechRatio = activeIndices.length / Math.max(1, nFrames);
  const preFrames = 12; // 240 ms
  const postFrames = 15; // 300 ms
  const startFrame = Math.max(0, activeIndices[0] - preFrames);
  const endFrame = Math.min(nFrames, activeIndices[activeIndices.length - 1] + 1 + postFrames);
  const startIdx = startFrame * frameLen;
  const endIdx = Math.min(n, endFrame * frameLen);
  const trimmed = samples.slice(startIdx, endIdx > startIdx ? endIdx : n);

  // Soft RMS normalization targeting -18 dBFS (~0.125 RMS) with peak ceiling 0.92
  let activeSqSum = 0;
  for (const idx of activeIndices) {
    activeSqSum += frameRms[idx] * frameRms[idx];
  }
  const activeRms = Math.sqrt(activeSqSum / activeIndices.length);

  let maxAbs = 0;
  for (let i = 0; i < trimmed.length; i++) {
    const a = Math.abs(trimmed[i]);
    if (a > maxAbs) maxAbs = a;
  }

  if (activeRms > 1e-5 && maxAbs > 1e-5) {
    let gain = 0.125 / activeRms;
    gain = Math.max(0.6, Math.min(gain, 12.0));
    gain = Math.min(gain, 0.92 / maxAbs);
    for (let i = 0; i < trimmed.length; i++) {
      trimmed[i] *= gain;
    }
  }

  return {
    samples: trimmed,
    hadSpeech: true,
    peakRms,
    durationS: trimmed.length / sampleRate,
    speechRatio,
  };
}

/** Encode mono Float32 PCM in [-1, 1] into a standard 44-byte header 16-bit PCM WAV byte buffer. */
export function encodePcm16Wav(samples: Float32Array, sampleRate = TARGET_STT_SAMPLE_RATE): Uint8Array {
  const numSamples = samples.length;
  const dataSize = numSamples * 2;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM fmt chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeStr(36, "data");
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    const int16 = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
    view.setInt16(offset, Math.max(-32768, Math.min(32767, int16)), true);
    offset += 2;
  }

  return new Uint8Array(buffer);
}

/** Merge PCM Float32 chunks -> 16 kHz mono -> HPF + DC removal -> silence trim + normalize -> WAV bytes. */
export function processPcmChunksToWav(
  chunks: Float32Array[],
  inputSampleRate: number
): ProcessedSpeechResult & { wavBytes: Uint8Array } {
  let totalLen = 0;
  for (const c of chunks) totalLen += c.length;
  if (totalLen === 0) {
    return {
      samples: new Float32Array(0),
      hadSpeech: false,
      peakRms: 0,
      durationS: 0,
      speechRatio: 0,
      wavBytes: new Uint8Array(0),
    };
  }

  const merged = new Float32Array(totalLen);
  let pos = 0;
  for (const c of chunks) {
    merged.set(c, pos);
    pos += c.length;
  }

  const resampled = resampleLinear(merged, inputSampleRate, TARGET_STT_SAMPLE_RATE);
  const filtered = highPassAndRemoveDc(resampled, TARGET_STT_SAMPLE_RATE);
  const processed = trimSilenceAndNormalize(filtered, TARGET_STT_SAMPLE_RATE);
  const wavBytes = processed.hadSpeech ? encodePcm16Wav(processed.samples, TARGET_STT_SAMPLE_RATE) : new Uint8Array(0);
  return { ...processed, wavBytes };
}

/* -------------------------------------------------------------------------- */
/* Browser AudioWorklet Processor + Zero-Cost Earcons + Capture Controller    */
/* -------------------------------------------------------------------------- */

const WORKLET_CODE = `
class KairoPcmTapProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input.length > 0 && input[0] && input[0].length > 0) {
      const ch0 = input[0];
      const n = ch0.length;
      const mono = new Float32Array(n);
      if (input.length > 1 && input[1] && input[1].length === n) {
        const ch1 = input[1];
        for (let i = 0; i < n; i++) mono[i] = (ch0[i] + ch1[i]) * 0.5;
      } else {
        mono.set(ch0);
      }
      this.port.postMessage(mono, [mono.buffer]);
    }
    return true;
  }
}
registerProcessor("kairo-pcm-tap", KairoPcmTapProcessor);
`;

function getAudioContextCtor(): typeof AudioContext | null {
  if (typeof window === "undefined") return null;
  return (
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext ||
    null
  );
}

/** Synthesize a tiny, subtle Web Audio tactile chime + Android haptic without external audio files. */
export function playVoiceCue(kind: "start" | "stop", existingCtx?: AudioContext | null): void {
  try {
    if (typeof navigator !== "undefined" && typeof navigator.vibrate === "function") {
      navigator.vibrate(kind === "start" ? 10 : 8);
    }
  } catch {
    // Ignore vibration permission errors
  }

  try {
    const Ctor = getAudioContextCtor();
    const owned = !existingCtx || existingCtx.state === "closed";
    const ctx = owned ? (Ctor ? new Ctor() : null) : existingCtx;
    if (!ctx || ctx.state === "closed") return;
    if (ctx.state === "suspended") {
      void ctx.resume().catch(() => undefined);
    }
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    if (kind === "start") {
      osc.frequency.setValueAtTime(520, now);
      osc.frequency.exponentialRampToValueAtTime(720, now + 0.055);
    } else {
      osc.frequency.setValueAtTime(640, now);
      osc.frequency.exponentialRampToValueAtTime(460, now + 0.05);
    }
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.032, now + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.065);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.07);
    if (owned) {
      window.setTimeout(() => {
        void ctx.close().catch(() => undefined);
      }, 150);
    }
  } catch {
    // Never let audio cue errors affect recording
  }
}

async function acquireConditionedMicStream(): Promise<MediaStream> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("HTTPS_REQUIRED");
  }
  try {
    return await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: { ideal: 1 },
        sampleRate: { ideal: TARGET_STT_SAMPLE_RATE },
      },
    });
  } catch (err) {
    const name = (err as DOMException | undefined)?.name;
    if (name === "OverconstrainedError" || name === "TypeError") {
      return navigator.mediaDevices.getUserMedia({ audio: true });
    }
    throw err;
  }
}

export class VoiceCaptureController {
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private analyser: AnalyserNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private legacyTapNode: ScriptProcessorNode | null = null;
  private silentGain: GainNode | null = null;
  private workletUrl: string | null = null;
  private mediaRecorder: MediaRecorder | null = null;
  private mediaChunks: Blob[] = [];
  private mediaMime = "audio/webm";
  private pcmChunks: Float32Array[] = [];
  private pcmTotalSamples = 0;
  private usePcm = false;
  private rafId = 0;
  private startedAt = 0;
  private active = false;
  private stopping = false;
  private peakRms = 0;
  private speechMs = 0;
  private lastPhase: SpeechPhase = "waiting";
  private audioBandsRef: MutableRefObject<number[]> | null = null;

  /**
   * Unlock AudioContext synchronously inside a user tap/keydown gesture BEFORE awaiting getUserMedia
   * so iOS Safari never leaves AudioContext suspended.
   */
  public primeInGesture(): void {
    if (this.ctx && this.ctx.state !== "closed") {
      if (this.ctx.state === "suspended") {
        void this.ctx.resume().catch(() => undefined);
      }
      return;
    }
    const Ctor = getAudioContextCtor();
    if (!Ctor) return;
    try {
      this.ctx = new Ctor();
      if (this.ctx.state === "suspended") {
        void this.ctx.resume().catch(() => undefined);
      }
    } catch {
      this.ctx = null;
    }
  }

  public isActive(): boolean {
    return this.active;
  }

  public async start(options: VoiceCaptureStartOptions): Promise<boolean> {
    if (this.active || this.stopping) return false;
    this.active = true;
    this.stopping = false;
    this.startedAt = performance.now();
    this.pcmChunks = [];
    this.pcmTotalSamples = 0;
    this.mediaChunks = [];
    this.usePcm = false;
    this.peakRms = 0;
    this.speechMs = 0;
    this.lastPhase = "waiting";
    this.audioBandsRef = options.audioBandsRef;

    this.primeInGesture();

    try {
      const stream = options.existingStream ?? (await acquireConditionedMicStream());
      if (!this.active) {
        stream.getTracks().forEach((t) => t.stop());
        return false;
      }
      this.stream = stream;

      const Ctor = getAudioContextCtor();
      if (!this.ctx || this.ctx.state === "closed") {
        this.ctx = Ctor ? new Ctor() : null;
      }
      if (this.ctx) {
        await this.ctx.resume().catch(() => undefined);
      }

      playVoiceCue("start", this.ctx);

      if (this.ctx) {
        const src = this.ctx.createMediaStreamSource(stream);
        const analyser = this.ctx.createAnalyser();
        analyser.fftSize = 256;
        analyser.smoothingTimeConstant = 0.65;
        src.connect(analyser);
        this.sourceNode = src;
        this.analyser = analyser;

        // Primary engine: AudioWorklet -> 16 kHz mono WAV
        if (this.ctx.audioWorklet && typeof AudioWorkletNode !== "undefined") {
          try {
            const blob = new Blob([WORKLET_CODE], { type: "application/javascript" });
            const url = URL.createObjectURL(blob);
            this.workletUrl = url;
            await this.ctx.audioWorklet.addModule(url);
            if (!this.active || !this.ctx) {
              this.cleanupResources();
              return false;
            }
            const node = new AudioWorkletNode(this.ctx, "kairo-pcm-tap", {
              numberOfInputs: 1,
              numberOfOutputs: 1,
              outputChannelCount: [1],
            });
            const maxSamples = Math.ceil((this.ctx.sampleRate || 48_000) * (MAX_CAPTURE_MS / 1000 + 1));
            node.port.onmessage = (ev: MessageEvent<Float32Array>) => {
              if (!this.active) return;
              const frame = ev.data;
              if (frame && frame.length > 0) {
                if (this.pcmTotalSamples < maxSamples) {
                  this.pcmChunks.push(frame);
                  this.pcmTotalSamples += frame.length;
                }
                options.onPcmFrame?.(frame, this.ctx?.sampleRate || 48_000);
              }
            };
            // Connect through zero-gain sink so Chrome/Safari render the worklet graph silently
            const zeroGain = this.ctx.createGain();
            zeroGain.gain.value = 0;
            src.connect(node);
            node.connect(zeroGain);
            zeroGain.connect(this.ctx.destination);
            this.workletNode = node;
            this.silentGain = zeroGain;
            this.usePcm = true;
            logClientEvent("info", "voice.capture", "start", {
              mode: options.triggerMode,
              capture_kind: "pcm_wav",
              sample_rate: this.ctx?.sampleRate || 48_000,
            });
          } catch (err) {
            this.usePcm = false;
            logClientEvent("warn", "voice.capture", "worklet_fallback_mediarecorder", {
              error: err instanceof Error ? err.message : String(err),
            });
          }
        }
      }

      // Automatic fail-safe: MediaRecorder with 32 kbps speech bitrate & 250 ms timeslice
      if (!this.usePcm) {
        if (this.ctx && this.sourceNode && options.onPcmFrame && typeof this.ctx.createScriptProcessor === "function") {
          try {
            const tap = this.ctx.createScriptProcessor(4096, 1, 1);
            const zeroGain = this.ctx.createGain();
            zeroGain.gain.value = 0;
            const sr = this.ctx.sampleRate || 48_000;
            tap.onaudioprocess = (ev: AudioProcessingEvent) => {
              if (!this.active) return;
              const ch = ev.inputBuffer.getChannelData(0);
              if (ch && ch.length > 0) {
                options.onPcmFrame?.(ch.slice(), sr);
              }
            };
            this.sourceNode.connect(tap);
            tap.connect(zeroGain);
            zeroGain.connect(this.ctx.destination);
            this.legacyTapNode = tap;
            this.silentGain = zeroGain;
          } catch {
            // Live caption tap is best-effort only
          }
        }
        const preferredTypes = [
          "audio/webm;codecs=opus",
          "audio/webm",
          "audio/mp4",
          "audio/ogg;codecs=opus",
        ];
        const chosenMime =
          typeof MediaRecorder !== "undefined"
            ? preferredTypes.find((t) => MediaRecorder.isTypeSupported(t)) || ""
            : "";
        const recOpts: MediaRecorderOptions = {};
        if (chosenMime) recOpts.mimeType = chosenMime;
        recOpts.audioBitsPerSecond = 32_000;
        let rec: MediaRecorder;
        try {
          rec = new MediaRecorder(stream, recOpts);
        } catch {
          rec = chosenMime ? new MediaRecorder(stream, { mimeType: chosenMime }) : new MediaRecorder(stream);
        }
        this.mediaMime = rec.mimeType || chosenMime || "audio/webm";
        rec.ondataavailable = (ev) => {
          if (ev.data.size > 0) this.mediaChunks.push(ev.data);
        };
        rec.start(250);
        this.mediaRecorder = rec;
      }

      this.startMeterAndVadLoop(options);
      return true;
    } catch (err) {
      this.active = false;
      if (options.existingStream && !this.stream) {
        options.existingStream.getTracks().forEach((t) => t.stop());
      }
      this.cleanupResources();
      const msg =
        err instanceof Error && err.message === "HTTPS_REQUIRED"
          ? "Microphone requires HTTPS or localhost"
          : (err as DOMException | undefined)?.name === "NotAllowedError"
            ? "Microphone permission denied — allow mic access in browser settings"
            : "Microphone unavailable — check browser mic permissions";
      options.onError?.(msg);
      return false;
    }
  }

  private startMeterAndVadLoop(options: VoiceCaptureStartOptions): void {
    const analyser = this.analyser;
    const freqData = analyser ? new Uint8Array(analyser.frequencyBinCount) : null;
    const timeFloat = analyser && typeof analyser.getFloatTimeDomainData === "function" ? new Float32Array(analyser.fftSize) : null;
    const timeByte = analyser ? new Uint8Array(analyser.fftSize) : null;

    let noiseFloor = 0.012;
    let calibratedSamples = 0;
    let consecutiveSpeechFrames = 0;
    let lastFrameAt = performance.now();
    let lastSpeechAt = 0;
    let autoStopped = false;

    const silenceLimitMs = options.isVideo ? 1850 : 1350;
    const minSpeechBeforeAutoStopMs = 320;
    const silentTimeoutMs = 12_000;
    const quietNudgeMs = 4_200;

    const emitPhase = (phase: SpeechPhase) => {
      if (phase !== this.lastPhase) {
        this.lastPhase = phase;
        options.onSpeechPhase?.(phase);
      }
    };

    const pump = (now: number) => {
      if (!this.active) return;
      const dt = Math.min(80, Math.max(0, now - lastFrameAt));
      lastFrameAt = now;
      const elapsed = now - this.startedAt;

      if (analyser && freqData) {
        analyser.getByteFrequencyData(freqData);
        // 5 speech-focused frequency bands across ~150 Hz - 4.2 kHz
        const bands = options.audioBandsRef.current;
        const avgRange = (lo: number, hi: number, floor: number) => {
          let sum = 0;
          const end = Math.min(freqData.length - 1, hi);
          const count = Math.max(1, end - lo + 1);
          for (let i = lo; i <= end; i++) sum += freqData[i];
          return Math.max(floor, sum / (count * 255));
        };
        bands[0] = avgRange(1, 3, 0.08);
        bands[1] = avgRange(4, 8, 0.10);
        bands[2] = avgRange(9, 15, 0.09);
        bands[3] = avgRange(16, 26, 0.08);
        bands[4] = avgRange(27, 42, 0.06);

        // Compute exact frame RMS for VAD
        let rms = 0;
        if (timeFloat) {
          analyser.getFloatTimeDomainData(timeFloat);
          let sq = 0;
          for (let i = 0; i < timeFloat.length; i++) sq += timeFloat[i] * timeFloat[i];
          rms = Math.sqrt(sq / timeFloat.length);
        } else if (timeByte) {
          analyser.getByteTimeDomainData(timeByte);
          let sq = 0;
          for (let i = 0; i < timeByte.length; i++) {
            const v = (timeByte[i] - 128) / 128;
            sq += v * v;
          }
          rms = Math.sqrt(sq / timeByte.length);
        }

        if (rms > this.peakRms) this.peakRms = rms;

        // Calibrate room noise floor during the initial 220 ms (and track gentle downward drift)
        if (elapsed < 220) {
          calibratedSamples += 1;
          noiseFloor = calibratedSamples === 1 ? rms : noiseFloor * 0.8 + rms * 0.2;
        } else if (rms < noiseFloor * 1.4) {
          noiseFloor = noiseFloor * 0.985 + rms * 0.015;
        }

        const speechThreshold = Math.max(0.014, noiseFloor * 2.5);
        if (rms >= speechThreshold) {
          consecutiveSpeechFrames += 1;
          if (consecutiveSpeechFrames >= 2) {
            this.speechMs += dt;
            lastSpeechAt = now;
            emitPhase("speaking");
          }
        } else {
          consecutiveSpeechFrames = 0;
        }
      }

      if (!autoStopped && !this.stopping) {
        if (elapsed >= MAX_CAPTURE_MS) {
          autoStopped = true;
          options.onAutoStop?.("max_duration");
          return;
        }
        if (options.triggerMode === "handsfree") {
          if (this.speechMs >= minSpeechBeforeAutoStopMs && lastSpeechAt > 0 && now - lastSpeechAt >= silenceLimitMs) {
            autoStopped = true;
            options.onAutoStop?.("silence");
            return;
          }
          if (this.speechMs < 80 && elapsed >= silentTimeoutMs) {
            autoStopped = true;
            options.onAutoStop?.("timeout_silent");
            return;
          }
          if (this.speechMs < 80 && elapsed >= quietNudgeMs) {
            emitPhase("quiet_nudge");
          }
        }
      }

      this.rafId = requestAnimationFrame(pump);
    };

    this.rafId = requestAnimationFrame(pump);
  }

  /**
   * Stop recording cleanly. When `submit` is true and `tailGraceMs > 0`, keeps capturing
   * for `tailGraceMs` before detaching tracks so releasing a hold button never clips the last syllable.
   */
  public async stop(params: { submit: boolean; tailGraceMs?: number }): Promise<VoiceCaptureResult | null> {
    if (!this.active || this.stopping) return null;
    this.stopping = true;

    const tailMs = params.submit ? Math.max(0, params.tailGraceMs ?? 0) : 0;
    if (tailMs > 0) {
      await new Promise<void>((resolve) => window.setTimeout(resolve, tailMs));
    }

    this.active = false;
    cancelAnimationFrame(this.rafId);
    this.rafId = 0;

    if (this.audioBandsRef) {
      const b = this.audioBandsRef.current;
      b[0] = 0.2;
      b[1] = 0.3;
      b[2] = 0.25;
      b[3] = 0.2;
      b[4] = 0.15;
    }

    const elapsedS = Math.max(0, (performance.now() - this.startedAt) / 1000);
    const sampleRate = this.ctx?.sampleRate || 48_000;
    const rec = this.mediaRecorder;
    this.mediaRecorder = null;

    if (rec && rec.state !== "inactive") {
      await new Promise<void>((resolve) => {
        rec.onstop = () => resolve();
        try {
          rec.stop();
        } catch {
          resolve();
        }
      });
    }

    if (params.submit) {
      playVoiceCue("stop", this.ctx);
    }

    const pcmChunks = this.pcmChunks;
    const mediaChunks = this.mediaChunks;
    const mediaMime = this.mediaMime;
    const usedPcm = this.usePcm;
    const observedPeak = this.peakRms;
    const observedSpeechMs = this.speechMs;

    this.pcmChunks = [];
    this.mediaChunks = [];
    this.cleanupResources();
    this.stopping = false;

    if (!params.submit) {
      logClientEvent("info", "voice.capture", "cancelled", { elapsed_s: Math.round(elapsedS * 100) / 100 });
      return null;
    }

    if (usedPcm && pcmChunks.length > 0) {
      const processed = processPcmChunksToWav(pcmChunks, sampleRate);
      if (!processed.hadSpeech || processed.wavBytes.byteLength <= 44) {
        logClientEvent("info", "voice.capture", "stop_silent", {
          capture_kind: "pcm_wav",
          duration_s: processed.durationS || elapsedS,
          peak_rms: Math.round(Math.max(observedPeak, processed.peakRms) * 10000) / 10000,
        });
        return {
          blob: new Blob([], { type: "audio/wav" }),
          mime: "audio/wav",
          durationS: processed.durationS || elapsedS,
          hadSpeech: false,
          peakRms: Math.max(observedPeak, processed.peakRms),
          speechRatio: 0,
          captureKind: "pcm_wav",
        };
      }
      const wavBuffer = new ArrayBuffer(processed.wavBytes.byteLength);
      new Uint8Array(wavBuffer).set(processed.wavBytes);
      logClientEvent("info", "voice.capture", "stop", {
        capture_kind: "pcm_wav",
        sample_rate: sampleRate,
        duration_s: processed.durationS,
        bytes: processed.wavBytes.byteLength,
        speech_ratio: processed.speechRatio,
        peak_rms: Math.round(Math.max(observedPeak, processed.peakRms) * 10000) / 10000,
      });
      return {
        blob: new Blob([wavBuffer], { type: "audio/wav" }),
        mime: "audio/wav",
        durationS: processed.durationS,
        hadSpeech: true,
        peakRms: Math.max(observedPeak, processed.peakRms),
        speechRatio: processed.speechRatio,
        captureKind: "pcm_wav",
      };
    }

    const fallbackBlob = new Blob(mediaChunks, { type: mediaMime || "audio/webm" });
    const hadFallbackSpeech =
      fallbackBlob.size >= 450 && (observedPeak >= 0.004 || observedSpeechMs >= 100 || elapsedS >= 0.35);
    logClientEvent("info", "voice.capture", "stop", {
      capture_kind: "media_recorder",
      mime: mediaMime || "audio/webm",
      duration_s: Math.round(elapsedS * 100) / 100,
      bytes: fallbackBlob.size,
      had_speech: hadFallbackSpeech,
      peak_rms: Math.round(observedPeak * 10000) / 10000,
    });
    return {
      blob: fallbackBlob,
      mime: mediaMime || "audio/webm",
      durationS: elapsedS,
      hadSpeech: hadFallbackSpeech,
      peakRms: observedPeak,
      speechRatio: observedSpeechMs > 0 ? Math.min(1, observedSpeechMs / Math.max(100, elapsedS * 1000)) : 1,
      captureKind: "media_recorder",
    };
  }

  public dispose(): void {
    this.active = false;
    this.stopping = false;
    cancelAnimationFrame(this.rafId);
    this.rafId = 0;
    if (this.mediaRecorder && this.mediaRecorder.state !== "inactive") {
      try {
        this.mediaRecorder.stop();
      } catch {
        // ignore
      }
    }
    this.mediaRecorder = null;
    this.pcmChunks = [];
    this.mediaChunks = [];
    this.cleanupResources();
  }

  private cleanupResources(): void {
    if (this.workletNode) {
      try {
        this.workletNode.port.onmessage = null;
        this.workletNode.disconnect();
      } catch {
        // ignore
      }
      this.workletNode = null;
    }
    if (this.legacyTapNode) {
      try {
        this.legacyTapNode.onaudioprocess = null;
        this.legacyTapNode.disconnect();
      } catch {
        // ignore
      }
      this.legacyTapNode = null;
    }
    if (this.silentGain) {
      try {
        this.silentGain.disconnect();
      } catch {
        // ignore
      }
      this.silentGain = null;
    }
    if (this.sourceNode) {
      try {
        this.sourceNode.disconnect();
      } catch {
        // ignore
      }
      this.sourceNode = null;
    }
    this.analyser = null;
    if (this.workletUrl) {
      URL.revokeObjectURL(this.workletUrl);
      this.workletUrl = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.ctx) {
      const ctxToClose = this.ctx;
      this.ctx = null;
      // Slight delay lets the short stop earcon finish cleanly before closing
      window.setTimeout(() => {
        void ctxToClose.close().catch(() => undefined);
      }, 120);
    }
  }
}
