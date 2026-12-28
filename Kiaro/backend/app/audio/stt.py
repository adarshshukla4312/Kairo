"""High-accuracy adaptive Speech-to-Text engine with NumPy WAV DSP, hallucination filtering,
Groq whisper-large-v3-turbo -> whisper-large-v3 escalation, and Cloudflare Workers AI fallback.
"""
from __future__ import annotations

import io
import logging
import math
import re
import wave
from dataclasses import dataclass
from typing import Any, Iterable, Protocol

import numpy as np

from app.contracts import STTTelemetry
from app.telemetry.logging import log_event
from app.telemetry.tracing import trace_span

MAX_AUDIO_BYTES = 24 * 1024 * 1024  # 24 MB safety cap below Groq's 25 MB limit
TARGET_SAMPLE_RATE = 16_000

_CORE_VOCAB_TERMS = (
    "KAIRO",
    "Groq",
    "ONNX",
    "RAG",
    "Advil",
    "ibuprofen",
    "acetaminophen",
    "Tylenol",
    "Warfarin",
    "NyQuil",
    "PostgreSQL",
    "Taj Mahal",
    "Python",
    "FDA",
    "USD",
    "INR",
    "API",
    "DAG",
)

# Phrases Whisper commonly hallucinates on silence / room tone / mic clicks.
_STRICT_PHANTOM_RE = re.compile(
    r"^(?:"
    r"thank\s+you\s+for\s+watching[.!]?|"
    r"thanks\s+for\s+watching[.!]?|"
    r"thanks\s+for\s+listening[.!]?|"
    r"please\s+(?:like\s+and\s+)?subscribe[.!]?|"
    r"like\s+and\s+subscribe[.!]?|"
    r"subtitles?\s+by\b.*|"
    r"captions?\s+by\b.*|"
    r"transcribed\s+by\b.*|"
    r"amara\.org\b.*|"
    r"mbc\s+news\b.*|"
    r"www\.\S+|"
    r"[.\s,\-!?♪♫🎵🎶*_()\[\]]+"
    r")$",
    re.IGNORECASE,
)

# Short phrases that are often hallucinated when Whisper confidence is weak,
# but should be preserved when spoken clearly with high confidence.
_WEAK_PHANTOM_RE = re.compile(
    r"^(?:"
    r"thank\s+you[.!]?|"
    r"thanks[.!]?|"
    r"you[.!]?|"
    r"bye(?:[\s,-]+bye)?[.!]?|"
    r"goodbye[.!]?|"
    r"okay[.!]?|"
    r"ok[.!]?|"
    r"so[.!]?|"
    r"uh+[.!]?|"
    r"um+[.!]?|"
    r"hmm+[.!]?|"
    r"oh[.!]?|"
    r"yeah[.!]?|"
    r"yes[.!]?|"
    r"no[.!]?"
    r")$",
    re.IGNORECASE,
)

_LANG_RE = re.compile(r"^[a-zA-Z]{2,3}$")
_WORD_RE = re.compile(r"[a-z0-9']+", re.IGNORECASE)
_REPEAT_PHRASE_RE = re.compile(r"\b(\w+(?:\s+\w+){0,5})(?:[\s,.;:!?]+\1){2,}\b", re.IGNORECASE)


class STTProviderSeam(Protocol):
    """Dependency-injected provider seam for multi-tier STT."""

    def call_groq_stt_verbose(
        self,
        audio_bytes: bytes,
        *,
        filename: str,
        content_type: str,
        model: str,
        language: str | None = "en",
        prompt: str | None = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ConditionedAudio:
    audio_bytes: bytes
    filename: str
    content_type: str
    duration_s: float
    peak_rms: float
    speech_ratio: float
    is_silent: bool
    was_wav: bool
    sample_rate: int


def normalize_language(language: str | None) -> str | None:
    """Validate ISO-639 language code; return None for 'auto' (multilingual auto-detect)."""
    if not language:
        return "en"
    clean = language.strip().lower()
    if clean in ("auto", "detect", "any", "multilingual"):
        return None
    if "-" in clean:
        clean = clean.split("-", 1)[0]
    if _LANG_RE.match(clean):
        return clean
    return "en"


def detect_audio_format(
    audio_bytes: bytes,
    filename: str = "speech.wav",
    content_type: str = "audio/wav",
) -> tuple[str, str]:
    """Detect real audio container from magic bytes and normalize (filename, content_type)."""
    head = audio_bytes[:16]
    detected_ext: str | None = None
    detected_mime: str | None = None

    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        detected_ext, detected_mime = "wav", "audio/wav"
    elif len(head) >= 4 and head[:4] == b"\x1a\x45\xdf\xa3":
        detected_ext, detected_mime = "webm", "audio/webm"
    elif len(head) >= 4 and head[:4] == b"OggS":
        detected_ext, detected_mime = "ogg", "audio/ogg"
    elif len(head) >= 8 and head[4:8] == b"ftyp":
        detected_ext, detected_mime = "m4a", "audio/mp4"
    elif len(head) >= 4 and head[:4] == b"fLaC":
        detected_ext, detected_mime = "flac", "audio/flac"
    elif len(head) >= 3 and (head[:3] == b"ID3" or (head[0] == 0xFF and (head[1] & 0xE0) == 0xE0)):
        detected_ext, detected_mime = "mp3", "audio/mpeg"

    if detected_ext and detected_mime:
        stem = (filename or "speech").rsplit(".", 1)[0].strip() or "speech"
        stem = re.sub(r"[^a-zA-Z0-9_-]", "_", stem)[:48] or "speech"
        return f"{stem}.{detected_ext}", detected_mime

    clean_mime = (content_type or "audio/webm").split(";")[0].strip().lower() or "audio/webm"
    ext_map = {
        "audio/wav": "wav",
        "audio/x-wav": "wav",
        "audio/wave": "wav",
        "audio/webm": "webm",
        "audio/mp4": "m4a",
        "audio/m4a": "m4a",
        "audio/x-m4a": "m4a",
        "audio/aac": "m4a",
        "audio/ogg": "ogg",
        "audio/flac": "flac",
        "audio/mpeg": "mp3",
    }
    ext = ext_map.get(clean_mime, "webm")
    norm_mime = "audio/wav" if ext == "wav" else ("audio/mp4" if ext == "m4a" else clean_mime)
    stem = (filename or "speech").rsplit(".", 1)[0].strip() or "speech"
    stem = re.sub(r"[^a-zA-Z0-9_-]", "_", stem)[:48] or "speech"
    return f"{stem}.{ext}", norm_mime


def _boxcar_smooth(samples: np.ndarray, window: int) -> np.ndarray:
    """Zero-phase O(N) vectorized moving average using cumulative sum."""
    if window <= 1 or samples.size <= 2:
        return samples.copy()
    w = min(window, samples.size)
    if w % 2 == 0:
        w = max(1, w - 1)
    pad = w // 2
    padded = np.pad(samples.astype(np.float64, copy=False), (pad, pad), mode="edge")
    cs = np.empty(padded.size + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(padded, out=cs[1:])
    return ((cs[w:] - cs[:-w]) / float(w)).astype(np.float32)


def _highpass_speech(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Remove DC offset and low-frequency rumble (< ~80 Hz) via zero-phase double-boxcar subtraction."""
    if samples.size < 16:
        return samples - np.mean(samples, dtype=np.float32)
    centered = samples - np.mean(samples, dtype=np.float32)
    # 2-pass moving average has a non-negative sinc^2 low-pass response (no overshoot/ringing).
    # For -3 dB around 80 Hz: W ~ round(0.32 * sample_rate / 80).
    w = max(3, int(round(0.32 * sample_rate / 80.0)))
    if w % 2 == 0:
        w += 1
    low_freq = _boxcar_smooth(_boxcar_smooth(centered, w), w)
    return (centered - low_freq).astype(np.float32)


def _resample_to_16k(samples: np.ndarray, src_rate: int) -> np.ndarray:
    """Resample mono float32 audio cleanly to 16 kHz with light anti-aliasing on downsampling."""
    if src_rate == TARGET_SAMPLE_RATE or samples.size < 2:
        return samples
    work = samples
    if src_rate > TARGET_SAMPLE_RATE * 1.4:
        ratio = int(round(src_rate / TARGET_SAMPLE_RATE))
        if ratio >= 2:
            work = _boxcar_smooth(samples, ratio)
    dst_len = max(1, int(round(samples.size * (TARGET_SAMPLE_RATE / float(src_rate)))))
    src_idx = np.linspace(0.0, float(work.size - 1), num=dst_len, dtype=np.float64)
    return np.interp(src_idx, np.arange(work.size, dtype=np.float64), work).astype(np.float32)


def _decode_pcm_wav(audio_bytes: bytes) -> tuple[np.ndarray, int] | None:
    """Decode uncompressed PCM WAV bytes into mono float32 in [-1.0, 1.0]."""
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            if n_channels < 1 or sr < 4000 or n_frames <= 0:
                return None
            raw = wf.readframes(n_frames)
    except Exception:
        return None

    if not raw:
        return None

    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8)
        n_samples = raw_u8.size // 3
        if n_samples == 0:
            return None
        b = raw_u8[: n_samples * 3].reshape(-1, 3).astype(np.int32)
        signed = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        return None

    if n_channels > 1:
        usable = (arr.size // n_channels) * n_channels
        if usable == 0:
            return None
        arr = arr[:usable].reshape(-1, n_channels).mean(axis=1, dtype=np.float32)

    return arr, sr


def _encode_pcm16_wav(samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    """Encode mono float32 samples in [-1, 1] into a clean 16-bit PCM WAV."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def condition_wav_for_whisper(
    audio_bytes: bytes,
    filename: str = "speech.wav",
    content_type: str = "audio/wav",
) -> ConditionedAudio:
    """Condition PCM WAV audio for Whisper (16 kHz mono, HPF, silence trim + pads, RMS gain).

    Non-WAV formats (WebM/Opus, MP4/AAC, OGG, FLAC, MP3) pass through with magic-byte-normalized
    filename and content type so upstream decoders handle them reliably.
    """
    norm_name, norm_mime = detect_audio_format(audio_bytes, filename, content_type)
    if norm_mime != "audio/wav":
        return ConditionedAudio(
            audio_bytes=audio_bytes,
            filename=norm_name,
            content_type=norm_mime,
            duration_s=0.0,
            peak_rms=0.0,
            speech_ratio=1.0,
            is_silent=False,
            was_wav=False,
            sample_rate=0,
        )

    decoded = _decode_pcm_wav(audio_bytes)
    if decoded is None:
        return ConditionedAudio(
            audio_bytes=audio_bytes,
            filename=norm_name,
            content_type=norm_mime,
            duration_s=0.0,
            peak_rms=0.0,
            speech_ratio=1.0,
            is_silent=False,
            was_wav=False,
            sample_rate=0,
        )

    samples, src_rate = decoded
    samples = _resample_to_16k(samples, src_rate)
    samples = _highpass_speech(samples, TARGET_SAMPLE_RATE)

    total_duration = samples.size / float(TARGET_SAMPLE_RATE)
    frame_len = int(TARGET_SAMPLE_RATE * 0.020)  # 20 ms = 320 samples
    n_frames = max(1, samples.size // frame_len)

    if samples.size >= frame_len:
        frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1, dtype=np.float64)).astype(np.float32)
    else:
        frame_rms = np.array([float(np.sqrt(np.mean(samples * samples, dtype=np.float64)))], dtype=np.float32)

    peak_rms = float(np.max(frame_rms)) if frame_rms.size else 0.0
    noise_floor = float(np.percentile(frame_rms, 15)) if frame_rms.size >= 5 else float(np.min(frame_rms))
    # Adaptive speech threshold above background room tone.
    # For uniform stationary noise (e.g. steady pink/white noise), max_rms stays close to noise_floor.
    speech_thresh = max(0.0065, noise_floor * 2.4)
    active_mask = frame_rms >= speech_thresh
    active_indices = np.flatnonzero(active_mask)

    # Also detect quiet speech where overall signal is very faint (e.g., -28 dBFS in quiet room)
    if active_indices.size == 0 and peak_rms >= 0.0028 and peak_rms > noise_floor * 2.2:
        quiet_thresh = max(0.0022, noise_floor * 1.9, peak_rms * 0.25)
        active_mask = frame_rms >= quiet_thresh
        active_indices = np.flatnonzero(active_mask)

    if peak_rms < 0.0025 or active_indices.size == 0:
        return ConditionedAudio(
            audio_bytes=audio_bytes,
            filename=norm_name,
            content_type="audio/wav",
            duration_s=round(total_duration, 2),
            peak_rms=round(peak_rms, 5),
            speech_ratio=0.0,
            is_silent=True,
            was_wav=True,
            sample_rate=TARGET_SAMPLE_RATE,
        )

    speech_ratio = float(active_indices.size) / float(max(1, n_frames))

    # Trim dead leading/trailing silence while keeping generous phoneme padding (220 ms pre, 280 ms post)
    pre_frames = 11  # 220 ms
    post_frames = 14  # 280 ms
    start_frame = max(0, int(active_indices[0]) - pre_frames)
    end_frame = min(n_frames, int(active_indices[-1]) + 1 + post_frames)
    start_idx = start_frame * frame_len
    end_idx = min(samples.size, end_frame * frame_len)
    trimmed = samples[start_idx:end_idx] if end_idx > start_idx else samples

    # Soft RMS loudness normalization targeting -18 dBFS (0.125 RMS) for quiet phone mics
    active_rms = float(np.sqrt(np.mean(frame_rms[active_indices] ** 2)))
    max_abs = float(np.max(np.abs(trimmed))) if trimmed.size else 0.0
    if active_rms > 1e-5 and max_abs > 1e-5:
        target_rms = 0.125
        gain = target_rms / active_rms
        gain = max(0.6, min(gain, 14.0))
        gain = min(gain, 0.92 / max_abs)
        trimmed = (trimmed * gain).astype(np.float32)

    out_wav = _encode_pcm16_wav(trimmed, TARGET_SAMPLE_RATE)
    out_dur = trimmed.size / float(TARGET_SAMPLE_RATE)
    return ConditionedAudio(
        audio_bytes=out_wav,
        filename=norm_name,
        content_type="audio/wav",
        duration_s=round(out_dur, 2),
        peak_rms=round(peak_rms, 5),
        speech_ratio=round(speech_ratio, 3),
        is_silent=False,
        was_wav=True,
        sample_rate=TARGET_SAMPLE_RATE,
    )


def build_stt_prompt(
    kb_titles: Iterable[str] | None = None,
    hint: str | None = None,
    *,
    max_chars: int = 560,
) -> str:
    """Build a concise Whisper vocabulary prompt (<= 224 tokens) without meta-instructions."""
    seen: set[str] = set()
    terms: list[str] = []

    def _add(item: str) -> None:
        cleaned = re.sub(r"[\r\n\t]+", " ", item).strip(" ,.;:")
        if not cleaned:
            return
        key = cleaned.lower()
        if key in seen:
            return
        seen.add(key)
        terms.append(cleaned)

    for term in _CORE_VOCAB_TERMS:
        _add(term)

    # Prioritize live request hint before static KB titles so truncation never drops it
    if hint:
        sanitized_hint = re.sub(r"[^a-zA-Z0-9\s,.\-'/?+]", " ", hint)
        sanitized_hint = re.sub(r"\s+", " ", sanitized_hint).strip()[:120]
        if sanitized_hint:
            _add(sanitized_hint)

    if kb_titles:
        for title in kb_titles:
            if not title:
                continue
            # Keep compact title phrases (max 5 words per title) to stay comfortably under Whisper's 224-token cap
            short = " ".join(title.strip().split()[:5])
            _add(short)
            if len(terms) >= 32:
                break

    joined = ", ".join(terms)
    if len(joined) > max_chars:
        joined = joined[:max_chars].rsplit(",", 1)[0].strip()
    return joined


def build_deepgram_keyterms(
    kb_titles: Iterable[str] | None = None,
    hint: str | None = None,
    *,
    max_terms: int = 25,
) -> list[str]:
    """Build a short deduplicated list of Deepgram Nova-3 keyterms (1-3 words each)."""
    seen: set[str] = set()
    terms: list[str] = []

    def _add(item: str) -> None:
        cleaned = re.sub(r"[^a-zA-Z0-9\-\s]", " ", item)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned or len(cleaned) < 2:
            return
        short = " ".join(cleaned.split()[:3])[:40]
        key = short.lower()
        if key in seen or len(terms) >= max_terms:
            return
        seen.add(key)
        terms.append(short)

    if hint:
        for chunk in re.split(r"[,;]+", hint):
            _add(chunk)

    for term in _CORE_VOCAB_TERMS:
        _add(term)

    if kb_titles:
        for title in kb_titles:
            if not title:
                continue
            for token in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", title):
                if token.lower() not in {"the", "and", "for", "with", "from", "policy", "guide", "overview", "log", "logs", "notes"}:
                    _add(token)
                    if len(terms) >= max_terms:
                        break
            if len(terms) >= max_terms:
                break

    return terms


def _is_prompt_echo(text: str, prompt_used: str | None) -> bool:
    """Detect when Whisper hallucinates our own vocabulary prompt on silent/noisy input."""
    if not prompt_used or not text:
        return False
    t_words = _WORD_RE.findall(text.lower())
    p_words = _WORD_RE.findall(prompt_used.lower())
    if len(t_words) < 4 or len(p_words) < 4:
        return False
    p_set = set(p_words)
    overlap = sum(1 for w in t_words if w in p_set) / float(len(t_words))
    # Also check contiguous 4-gram match inside prompt
    p_str = " ".join(p_words)
    t_str = " ".join(t_words)
    if t_str in p_str and len(t_words) >= 4:
        return True
    if overlap >= 0.78 and len(t_words) >= 5:
        return True
    return False


def clean_transcript(text: str) -> str:
    """Clean Whisper formatting noise and collapse stuck repetitive phrase loops."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return ""
    # Collapse 3+ consecutive repetitions of the same 1-6 word phrase down to 1 occurrence
    cleaned = _REPEAT_PHRASE_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def parse_and_filter_whisper_response(
    body: dict[str, Any],
    *,
    engine: str,
    requested_language: str | None = "en",
    prompt_used: str | None = None,
    speech_ratio: float = 1.0,
    fallback_duration_s: float = 0.0,
) -> tuple[str, STTTelemetry, bool, str]:
    """Parse Groq verbose_json (or Cloudflare result), strip hallucinated segments, and flag escalation."""
    raw_text = str(body.get("text") or "").strip()
    detected_lang = str(
        body.get("language")
        or (body.get("transcription_info") or {}).get("language")
        or requested_language
        or "en"
    ).strip().lower()[:12]
    duration_s = float(body.get("duration") or fallback_duration_s or 0.0)
    raw_segments = body.get("segments")
    segments = raw_segments if isinstance(raw_segments, list) else []

    kept_texts: list[str] = []
    kept_lps: list[float] = []
    kept_nsps: list[float] = []
    kept_crs: list[float] = []
    filtered_count = 0

    has_structured_segments = any(isinstance(s, dict) and "text" in s for s in segments)
    if has_structured_segments:
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            seg_txt = clean_transcript(str(seg.get("text") or ""))
            if not seg_txt:
                continue
            lp = float(seg.get("avg_logprob", -0.25))
            nsp = float(seg.get("no_speech_prob", 0.05))
            cr = float(seg.get("compression_ratio", 1.0))

            # Rule 1: High no-speech probability or garbled/looping decoding
            if nsp >= 0.68:
                filtered_count += 1
                continue
            if nsp >= 0.52 and lp < -0.65:
                filtered_count += 1
                continue
            if cr >= 2.4:
                filtered_count += 1
                continue
            if lp < -1.25:
                filtered_count += 1
                continue

            # Rule 2: Prompt-echo hallucination
            if _is_prompt_echo(seg_txt, prompt_used):
                filtered_count += 1
                continue

            # Rule 3: Unmistakable YouTube/caption hallucination artifacts
            if _STRICT_PHANTOM_RE.match(seg_txt) and (nsp >= 0.12 or lp < -0.40 or duration_s < 2.8):
                filtered_count += 1
                continue

            # Rule 4: Weak phantom single-word artifacts (only drop when confidence is shaky)
            if _WEAK_PHANTOM_RE.match(seg_txt) and (nsp >= 0.28 or lp < -0.55):
                filtered_count += 1
                continue

            kept_texts.append(seg_txt)
            kept_lps.append(lp)
            kept_nsps.append(nsp)
            kept_crs.append(cr)

        final_text = clean_transcript(" ".join(kept_texts))
        if kept_lps:
            avg_lp = sum(kept_lps) / len(kept_lps)
            max_nsp = max(kept_nsps)
            max_cr = max(kept_crs)
        else:
            all_lps = [float(s.get("avg_logprob", -0.8)) for s in segments if isinstance(s, dict)]
            all_nsps = [float(s.get("no_speech_prob", 0.75)) for s in segments if isinstance(s, dict)]
            all_crs = [float(s.get("compression_ratio", 1.0)) for s in segments if isinstance(s, dict)]
            avg_lp = (sum(all_lps) / len(all_lps)) if all_lps else -0.9
            max_nsp = max(all_nsps) if all_nsps else 0.85
            max_cr = max(all_crs) if all_crs else 1.0
    else:
        # Plain response (e.g., Cloudflare Workers AI or text-only response)
        final_text = clean_transcript(raw_text)
        avg_lp = -0.22
        max_nsp = 0.05
        max_cr = 1.0
        if final_text and _is_prompt_echo(final_text, prompt_used):
            final_text = ""
            filtered_count += 1
        elif final_text and _STRICT_PHANTOM_RE.match(final_text):
            final_text = ""
            filtered_count += 1

    # Final full-transcript prompt-echo check
    if final_text and _is_prompt_echo(final_text, prompt_used):
        final_text = ""
        filtered_count += 1

    telemetry = STTTelemetry(
        avg_logprob=round(avg_lp, 3),
        no_speech_prob=round(max_nsp, 3),
        duration_s=round(duration_s, 2),
        engine=engine,
        language=detected_lang or "en",
        escalated=False,
        compression_ratio=round(max_cr, 3),
        speech_ratio=round(speech_ratio, 3),
        filtered_segments=filtered_count,
    )

    # Decide if Tier 2 accuracy escalation (whisper-large-v3) is worthwhile
    escalate_reason = ""
    if not final_text and speech_ratio >= 0.08 and duration_s >= 0.35:
        escalate_reason = "empty_despite_speech"
    elif avg_lp < -0.50:
        escalate_reason = f"low_logprob({avg_lp:.2f})"
    elif max_nsp >= 0.45:
        escalate_reason = f"borderline_no_speech({max_nsp:.2f})"
    elif max_cr >= 2.2:
        escalate_reason = f"high_compression({max_cr:.2f})"
    elif filtered_count > 0 and not final_text:
        escalate_reason = "all_segments_filtered"

    return final_text, telemetry, bool(escalate_reason), escalate_reason


def _candidate_quality_score(text: str, tel: STTTelemetry) -> float:
    """Rank two STT candidates (higher is better); strongly prefers non-empty confident speech."""
    if not text.strip():
        return -10.0
    cr_penalty = max(0.0, tel.compression_ratio - 1.8) * 0.6
    return tel.avg_logprob - (1.4 * tel.no_speech_prob) - cr_penalty


class AdaptiveSTTEngine:
    """Three-tier free STT engine:
    1. Condition audio (magic-byte normalization + NumPy 16 kHz WAV DSP + silence gate)
    2. Tier 1: Groq whisper-large-v3-turbo (fast, temperature=0, domain prompt, hallucination filter)
    3. Tier 2: Automatic accuracy escalation to Groq whisper-large-v3 on low confidence / noisy audio
    4. Tier 3: Automatic cross-provider fallback to Cloudflare Workers AI @cf/openai/whisper-large-v3-turbo
    """

    def __init__(self, hub: Any) -> None:
        self._hub = hub

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "speech.wav",
        content_type: str = "audio/wav",
        language: str | None = "en",
        kb_titles: Iterable[str] | None = None,
        hint: str | None = None,
    ) -> tuple[str, STTTelemetry]:
        text, tel, _ = self.transcribe_with_audio(
            audio_bytes,
            filename=filename,
            content_type=content_type,
            language=language,
            kb_titles=kb_titles,
            hint=hint,
        )
        return text, tel

    def transcribe_with_audio(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "speech.wav",
        content_type: str = "audio/wav",
        language: str | None = "en",
        kb_titles: Iterable[str] | None = None,
        hint: str | None = None,
    ) -> tuple[str, STTTelemetry, ConditionedAudio]:
        if not audio_bytes:
            raise ValueError("Empty audio upload")
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise OverflowError("Audio payload exceeds 24 MB limit")

        req_lang = normalize_language(language)
        with trace_span(
            "stt",
            "transcribe",
            attributes={
                "input_bytes": len(audio_bytes),
                "requested_language": req_lang or "auto",
                "has_hint": bool(hint),
            },
            inputs={
                "filename": filename,
                "content_type": content_type,
                "input_bytes": len(audio_bytes),
                "requested_language": req_lang or "auto",
                "has_hint": bool(hint),
            },
        ) as sp:
            with trace_span(
                "stt",
                "dsp_condition",
                inputs={"filename": filename, "content_type": content_type, "input_bytes": len(audio_bytes)},
            ) as dsp_sp:
                conditioned = condition_wav_for_whisper(audio_bytes, filename=filename, content_type=content_type)
                dsp_out = {
                    "was_wav": conditioned.was_wav,
                    "content_type": conditioned.content_type,
                    "duration_s": conditioned.duration_s,
                    "peak_rms": conditioned.peak_rms,
                    "speech_ratio": conditioned.speech_ratio,
                    "is_silent": conditioned.is_silent,
                }
                dsp_sp.set_attributes(**dsp_out)
                dsp_sp.set_outputs(**dsp_out)

            # Short-circuit dead silence locally (0 API calls, 0 hallucinations)
            if conditioned.is_silent:
                sp.set_status("skipped")
                sp.set_attributes(engine="local_silence_gate", duration_s=conditioned.duration_s, text_len=0)
                sp.set_outputs(text="", engine="local_silence_gate", duration_s=conditioned.duration_s, is_silent=True)
                return "", STTTelemetry(
                    avg_logprob=-1.5,
                    no_speech_prob=0.99,
                    duration_s=conditioned.duration_s,
                    engine="local_silence_gate",
                    language=req_lang or "en",
                    escalated=False,
                    compression_ratio=1.0,
                    speech_ratio=0.0,
                    filtered_segments=0,
                ), conditioned

            # Backward compatibility for simple fake hubs in unit tests that only define call_groq_stt
            if (
                not hasattr(self._hub, "call_deepgram_stt")
                and not hasattr(self._hub, "call_groq_stt_verbose")
                and hasattr(self._hub, "call_groq_stt")
            ):
                txt, tel = self._hub.call_groq_stt(
                    conditioned.audio_bytes,
                    filename=conditioned.filename,
                    content_type=conditioned.content_type,
                )
                sp.set_attributes(engine=tel.engine, escalated=tel.escalated, text_len=len(txt))
                return txt, tel, conditioned

            prompt = build_stt_prompt(kb_titles=kb_titles, hint=hint)
            errors: list[str] = []

            # Tier 0 (Primary Cloud): Deepgram Nova-3 with KB keyterms
            dg_ready = hasattr(self._hub, "call_deepgram_stt") and (
                not hasattr(self._hub, "deepgram_configured") or self._hub.deepgram_configured()
            )
            if dg_ready:
                try:
                    keyterms = build_deepgram_keyterms(kb_titles=kb_titles, hint=hint)
                    with trace_span(
                        "stt",
                        "tier1_deepgram_nova3",
                        attributes={"model": "nova-3", "keyterm_count": len(keyterms)},
                        inputs={
                            "model": "nova-3",
                            "language": req_lang or "multi",
                            "duration_s": conditioned.duration_s,
                            "speech_ratio": conditioned.speech_ratio,
                            "bytes": len(conditioned.audio_bytes),
                        },
                    ) as dg_sp:
                        raw_dg = self._hub.call_deepgram_stt(
                            conditioned.audio_bytes,
                            content_type=conditioned.content_type,
                            language=req_lang,
                            keyterms=keyterms,
                        )
                        dg_txt = clean_transcript(str(raw_dg.get("text") or ""))
                        dg_conf = max(0.0, min(1.0, float(raw_dg.get("confidence") or 0.0)))
                        dg_dur = float(raw_dg.get("duration") or conditioned.duration_s or 0.0)
                        dg_lang = str(raw_dg.get("language") or req_lang or "en").strip().lower()[:12]
                        filtered_dg = 0
                        if dg_txt and _STRICT_PHANTOM_RE.match(dg_txt):
                            dg_txt = ""
                            filtered_dg = 1
                        avg_lp = round(math.log(max(dg_conf, 0.05)), 3) if dg_txt else -1.5
                        nsp = round(0.95 if not dg_txt else max(0.0, (1.0 - dg_conf) * 0.5), 3)
                        dg_tel = STTTelemetry(
                            avg_logprob=avg_lp,
                            no_speech_prob=nsp,
                            duration_s=round(dg_dur, 2),
                            engine="deepgram_nova3",
                            language=dg_lang or "en",
                            escalated=False,
                            compression_ratio=1.0,
                            speech_ratio=round(conditioned.speech_ratio, 3),
                            filtered_segments=filtered_dg,
                        )
                        dg_out = {
                            "text": dg_txt[:400],
                            "confidence": round(dg_conf, 4),
                            "avg_logprob": dg_tel.avg_logprob,
                            "no_speech_prob": dg_tel.no_speech_prob,
                            "duration_s": dg_tel.duration_s,
                            "text_len": len(dg_txt),
                        }
                        dg_sp.set_attributes(**{k: v for k, v in dg_out.items() if k != "text"})
                        dg_sp.set_outputs(**dg_out)

                    if dg_txt and dg_conf >= 0.40:
                        sp.set_attributes(
                            engine=dg_tel.engine,
                            escalated=False,
                            avg_logprob=dg_tel.avg_logprob,
                            no_speech_prob=dg_tel.no_speech_prob,
                            filtered_segments=dg_tel.filtered_segments,
                            text_len=len(dg_txt),
                        )
                        sp.set_outputs(
                            text=dg_txt[:500],
                            engine=dg_tel.engine,
                            language=dg_tel.language,
                            escalated=False,
                            duration_s=dg_tel.duration_s,
                            avg_logprob=dg_tel.avg_logprob,
                            no_speech_prob=dg_tel.no_speech_prob,
                            filtered_segments=dg_tel.filtered_segments,
                        )
                        return dg_txt, dg_tel, conditioned
                    errors.append(f"deepgram_low_conf_or_empty(conf={dg_conf:.2f})")
                    log_event("stt", "deepgram_fallback_to_groq", level=logging.WARNING, conf=round(dg_conf, 3), empty=not dg_txt)
                except Exception as exc:
                    errors.append(f"deepgram: {exc}")
                    log_event("stt", "deepgram_failed", level=logging.WARNING, error=str(exc)[:160])

            tier1_result: tuple[str, STTTelemetry] | None = None
            should_escalate = False

            # Tier 1: Groq whisper-large-v3-turbo (ultra-fast primary)
            if hasattr(self._hub, "call_groq_stt_verbose"):
                try:
                    with trace_span(
                        "stt",
                        "tier1_groq_turbo",
                        attributes={"model": "whisper-large-v3-turbo"},
                        inputs={
                            "model": "whisper-large-v3-turbo",
                            "language": req_lang or "auto",
                            "duration_s": conditioned.duration_s,
                            "speech_ratio": conditioned.speech_ratio,
                            "bytes": len(conditioned.audio_bytes),
                        },
                    ) as t1_sp:
                        raw1 = self._hub.call_groq_stt_verbose(
                            conditioned.audio_bytes,
                            filename=conditioned.filename,
                            content_type=conditioned.content_type,
                            model="whisper-large-v3-turbo",
                            language=req_lang,
                            prompt=prompt,
                        )
                        txt1, tel1, should_escalate, esc_reason = parse_and_filter_whisper_response(
                            raw1,
                            engine="groq_whisper_turbo",
                            requested_language=req_lang,
                            prompt_used=prompt,
                            speech_ratio=conditioned.speech_ratio,
                            fallback_duration_s=conditioned.duration_s,
                        )
                        t1_out = {
                            "text": txt1[:400],
                            "avg_logprob": tel1.avg_logprob,
                            "no_speech_prob": tel1.no_speech_prob,
                            "compression_ratio": tel1.compression_ratio,
                            "filtered_segments": tel1.filtered_segments,
                            "should_escalate": should_escalate,
                            "escalate_reason": esc_reason,
                            "text_len": len(txt1),
                        }
                        t1_sp.set_attributes(**{k: v for k, v in t1_out.items() if k != "text"})
                        t1_sp.set_outputs(**t1_out)
                    tier1_result = (txt1, tel1)
                except Exception as exc:
                    errors.append(f"groq_turbo: {exc}")
                    should_escalate = True
                    log_event("stt", "tier1_failed", level=logging.WARNING, error=str(exc)[:160])

                # Tier 2: Automatic accuracy escalation to full Groq whisper-large-v3
                if should_escalate:
                    try:
                        with trace_span(
                            "stt",
                            "tier2_groq_large_v3",
                            attributes={"model": "whisper-large-v3"},
                            inputs={
                                "model": "whisper-large-v3",
                                "language": req_lang or "auto",
                                "duration_s": conditioned.duration_s,
                                "speech_ratio": conditioned.speech_ratio,
                                "bytes": len(conditioned.audio_bytes),
                            },
                        ) as t2_sp:
                            raw2 = self._hub.call_groq_stt_verbose(
                                conditioned.audio_bytes,
                                filename=conditioned.filename,
                                content_type=conditioned.content_type,
                                model="whisper-large-v3",
                                language=req_lang,
                                prompt=prompt,
                            )
                            txt2, tel2, _, _ = parse_and_filter_whisper_response(
                                raw2,
                                engine="groq_whisper_large_v3",
                                requested_language=req_lang,
                                prompt_used=prompt,
                                speech_ratio=conditioned.speech_ratio,
                                fallback_duration_s=conditioned.duration_s,
                            )
                            tel2 = tel2.model_copy(update={"escalated": True})
                            if tier1_result is None:
                                winner_txt, winner_tel, won_t2 = txt2, tel2, True
                            else:
                                t1_txt, t1_tel = tier1_result
                                won_t2 = _candidate_quality_score(txt2, tel2) >= _candidate_quality_score(t1_txt, t1_tel)
                                winner_txt, winner_tel = (txt2, tel2) if won_t2 else (t1_txt, t1_tel)
                            t2_out = {
                                "text": txt2[:400],
                                "won_quality_ranking": won_t2,
                                "avg_logprob": tel2.avg_logprob,
                                "no_speech_prob": tel2.no_speech_prob,
                                "filtered_segments": tel2.filtered_segments,
                                "text_len": len(txt2),
                            }
                            t2_sp.set_attributes(**{k: v for k, v in t2_out.items() if k != "text"})
                            t2_sp.set_outputs(**t2_out)
                        sp.set_attributes(
                            engine=winner_tel.engine,
                            escalated=winner_tel.escalated,
                            avg_logprob=winner_tel.avg_logprob,
                            no_speech_prob=winner_tel.no_speech_prob,
                            filtered_segments=winner_tel.filtered_segments,
                            text_len=len(winner_txt),
                        )
                        sp.set_outputs(
                            text=winner_txt[:500],
                            engine=winner_tel.engine,
                            language=winner_tel.language,
                            escalated=winner_tel.escalated,
                            duration_s=winner_tel.duration_s,
                            avg_logprob=winner_tel.avg_logprob,
                            no_speech_prob=winner_tel.no_speech_prob,
                            filtered_segments=winner_tel.filtered_segments,
                        )
                        return winner_txt, winner_tel, conditioned
                    except Exception as exc:
                        errors.append(f"groq_v3: {exc}")
                        log_event("stt", "tier2_failed", level=logging.WARNING, error=str(exc)[:160])
                        if tier1_result is not None:
                            t1_txt, t1_tel = tier1_result
                            sp.set_status("fallback")
                            sp.set_attributes(
                                engine=t1_tel.engine,
                                escalated=False,
                                avg_logprob=t1_tel.avg_logprob,
                                no_speech_prob=t1_tel.no_speech_prob,
                                text_len=len(t1_txt),
                            )
                            return t1_txt, t1_tel, conditioned
                elif tier1_result is not None:
                    t1_txt, t1_tel = tier1_result
                    sp.set_attributes(
                        engine=t1_tel.engine,
                        escalated=False,
                        avg_logprob=t1_tel.avg_logprob,
                        no_speech_prob=t1_tel.no_speech_prob,
                        filtered_segments=t1_tel.filtered_segments,
                        text_len=len(t1_txt),
                    )
                    sp.set_outputs(
                        text=t1_txt[:500],
                        engine=t1_tel.engine,
                        language=t1_tel.language,
                        escalated=False,
                        duration_s=t1_tel.duration_s,
                        avg_logprob=t1_tel.avg_logprob,
                        no_speech_prob=t1_tel.no_speech_prob,
                        filtered_segments=t1_tel.filtered_segments,
                    )
                    return t1_txt, t1_tel, conditioned

            # Tier 3: Cross-provider free fallback to Cloudflare Workers AI
            if hasattr(self._hub, "call_cloudflare_stt"):
                try:
                    with trace_span(
                        "stt",
                        "tier3_cloudflare_fallback",
                        attributes={"model": "@cf/openai/whisper-large-v3-turbo", "prior_errors": errors},
                    ) as t3_sp:
                        t3_sp.set_status("fallback")
                        raw_cf = self._hub.call_cloudflare_stt(
                            conditioned.audio_bytes,
                            language=req_lang,
                            prompt=prompt,
                        )
                        txt_cf, tel_cf, _, _ = parse_and_filter_whisper_response(
                            raw_cf,
                            engine="cloudflare_whisper_turbo",
                            requested_language=req_lang,
                            prompt_used=prompt,
                            speech_ratio=conditioned.speech_ratio,
                            fallback_duration_s=conditioned.duration_s,
                        )
                        tel_cf = tel_cf.model_copy(update={"escalated": True})
                        t3_out = {"text": txt_cf[:400], "avg_logprob": tel_cf.avg_logprob, "text_len": len(txt_cf)}
                        t3_sp.set_attributes(text_len=len(txt_cf), avg_logprob=tel_cf.avg_logprob)
                        t3_sp.set_outputs(**t3_out)
                    sp.set_status("fallback")
                    sp.set_attributes(engine=tel_cf.engine, escalated=True, text_len=len(txt_cf))
                    sp.set_outputs(text=txt_cf[:500], engine=tel_cf.engine, escalated=True, language=tel_cf.language, duration_s=tel_cf.duration_s)
                    return txt_cf, tel_cf, conditioned
                except Exception as exc:
                    errors.append(f"cloudflare_stt: {exc}")
                    log_event("stt", "tier3_failed", level=logging.ERROR, error=str(exc)[:160])

            raise RuntimeError("; ".join(errors) if errors else "No STT provider available")
