"""Vertical-slice tests for WAV DSP conditioning, hallucination filtering, and 3-tier AdaptiveSTTEngine."""
from __future__ import annotations

import io
import wave
from typing import Any

import numpy as np
import pytest
from app.audio.stt import (
    MAX_AUDIO_BYTES,
    TARGET_SAMPLE_RATE,
    AdaptiveSTTEngine,
    build_stt_prompt,
    clean_transcript,
    condition_wav_for_whisper,
    detect_audio_format,
    normalize_language,
    parse_and_filter_whisper_response,
)


def _make_wav(
    samples: np.ndarray,
    *,
    sample_rate: int = 16_000,
    channels: int = 1,
    sampwidth: int = 2,
) -> bytes:
    arr = np.clip(samples, -1.0, 1.0)
    if channels == 2:
        arr = np.column_stack([arr, arr]).reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        if sampwidth == 2:
            wf.writeframes(np.round(arr * 32767.0).astype("<i2").tobytes())
        elif sampwidth == 1:
            wf.writeframes(np.round((arr + 1.0) * 127.5).astype(np.uint8).tobytes())
        else:
            raise ValueError(f"Unsupported sampwidth: {sampwidth}")
    return buf.getvalue()


def _speech_burst(
    *,
    sample_rate: int = 16_000,
    lead_s: float = 0.0,
    speech_s: float = 0.8,
    trail_s: float = 0.0,
    amp: float = 0.25,
    dc_offset: float = 0.0,
    hum_amp: float = 0.0,
) -> np.ndarray:
    total = int((lead_s + speech_s + trail_s) * sample_rate)
    t = np.arange(total, dtype=np.float32) / float(sample_rate)
    sig = np.zeros(total, dtype=np.float32)
    i0 = int(lead_s * sample_rate)
    i1 = i0 + int(speech_s * sample_rate)
    ts = np.arange(i1 - i0, dtype=np.float32) / float(sample_rate)
    # Multi-harmonic speech-like formants (320 Hz + 780 Hz + 1450 Hz) with syllable envelope
    env = 0.6 + 0.4 * np.sin(2.0 * np.pi * 4.0 * ts)
    voice = (
        0.55 * np.sin(2.0 * np.pi * 320.0 * ts)
        + 0.30 * np.sin(2.0 * np.pi * 780.0 * ts)
        + 0.15 * np.sin(2.0 * np.pi * 1450.0 * ts)
    )
    sig[i0:i1] = (amp * env * voice).astype(np.float32)
    if hum_amp > 0.0:
        sig += (hum_amp * np.sin(2.0 * np.pi * 30.0 * t)).astype(np.float32)
    if dc_offset != 0.0:
        sig += np.float32(dc_offset)
    return sig


class FakeSTTHub:
    """Seam-level fake provider hub recording calls for Groq verbose & Cloudflare STT."""

    def __init__(
        self,
        *,
        turbo_resp: dict[str, Any] | Exception | None = None,
        v3_resp: dict[str, Any] | Exception | None = None,
        cf_resp: dict[str, Any] | Exception | None = None,
    ) -> None:
        self.turbo_resp = turbo_resp
        self.v3_resp = v3_resp
        self.cf_resp = cf_resp
        self.calls: list[dict[str, Any]] = []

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
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "provider": "groq",
                "model": model,
                "filename": filename,
                "content_type": content_type,
                "language": language,
                "prompt": prompt,
                "size": len(audio_bytes),
            }
        )
        target = self.turbo_resp if "turbo" in model else self.v3_resp
        if isinstance(target, Exception):
            raise target
        if target is None:
            raise RuntimeError(f"Unconfigured mock for {model}")
        return target

    def call_cloudflare_stt(
        self,
        audio_bytes: bytes,
        *,
        language: str | None = "en",
        prompt: str | None = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "provider": "cloudflare",
                "language": language,
                "prompt": prompt,
                "size": len(audio_bytes),
            }
        )
        if isinstance(self.cf_resp, Exception):
            raise self.cf_resp
        if self.cf_resp is None:
            raise RuntimeError("Unconfigured Cloudflare mock")
        return self.cf_resp


def test_detect_audio_format_reconciles_magic_bytes() -> None:
    wav_bytes = _make_wav(_speech_burst(speech_s=0.3))
    assert detect_audio_format(wav_bytes, "clip.webm", "audio/webm;codecs=opus") == ("clip.wav", "audio/wav")

    webm_bytes = b"\x1a\x45\xdf\xa3" + b"\x00" * 32
    assert detect_audio_format(webm_bytes, "voice.bin", "application/octet-stream") == ("voice.webm", "audio/webm")

    mp4_bytes = b"\x00\x00\x00\x20ftypisom" + b"\x00" * 24
    assert detect_audio_format(mp4_bytes, "safari.webm", "audio/mp4;codecs=mp4a.40.2") == ("safari.m4a", "audio/mp4")

    ogg_bytes = b"OggS" + b"\x00" * 32
    assert detect_audio_format(ogg_bytes, "note", "audio/ogg;codecs=opus") == ("note.ogg", "audio/ogg")

    assert normalize_language("auto") is None
    assert normalize_language("en-US") == "en"
    assert normalize_language("hi-IN") == "hi"
    assert normalize_language("invalid_lang_code") == "en"


def test_condition_wav_resamples_trims_normalizes_and_gates_silence() -> None:
    # 1. Pure silence must be short-circuited locally
    silent_wav = _make_wav(np.zeros(16_000, dtype=np.float32))
    cond_silent = condition_wav_for_whisper(silent_wav)
    assert cond_silent.is_silent is True
    assert cond_silent.speech_ratio == 0.0

    # 2. Quiet stereo 48 kHz WAV with 1.5s leading/trailing silence + DC offset + 30 Hz rumble
    sig = _speech_burst(
        sample_rate=48_000,
        lead_s=1.5,
        speech_s=0.7,
        trail_s=1.5,
        amp=0.015,  # very quiet phone mic
        dc_offset=0.12,
        hum_amp=0.04,
    )
    raw_wav = _make_wav(sig, sample_rate=48_000, channels=2)
    cond = condition_wav_for_whisper(raw_wav, filename="phone.webm", content_type="audio/webm")

    assert cond.is_silent is False
    assert cond.was_wav is True
    assert cond.filename == "phone.wav"
    assert cond.content_type == "audio/wav"
    assert cond.sample_rate == TARGET_SAMPLE_RATE
    # 3.7s input with 0.7s speech + 0.5s total padding should trim down well below 2.0s
    assert 0.9 <= cond.duration_s <= 1.8

    # Verify output WAV is valid 16 kHz mono 16-bit PCM and louder than raw quiet input
    with wave.open(io.BytesIO(cond.audio_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16_000
        out_samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0

    assert abs(float(np.mean(out_samples))) < 0.01  # DC removed
    out_rms = float(np.sqrt(np.mean(out_samples**2)))
    assert out_rms > 0.05  # Quiet speech boosted cleanly
    assert float(np.max(np.abs(out_samples))) <= 0.95  # Peak safely limited


def test_whisper_hallucination_filtering_and_prompt_echo_rejection() -> None:
    prompt = build_stt_prompt(kb_titles=["PostgreSQL Backup & RPO Policy", "Campus ADA CART Policy"])
    assert "KAIRO" in prompt
    assert "PostgreSQL Backup" in prompt

    # 1. Mixed valid + silent phantom segment + looping segment
    body = {
        "language": "en",
        "duration": 3.4,
        "text": "Where is the Taj Mahal located? Thank you for watching!",
        "segments": [
            {
                "text": "Where is the Taj Mahal located?",
                "avg_logprob": -0.18,
                "no_speech_prob": 0.02,
                "compression_ratio": 1.15,
            },
            {
                "text": "Thank you for watching!",
                "avg_logprob": -0.62,
                "no_speech_prob": 0.45,
                "compression_ratio": 1.1,
            },
            {
                "text": "loop loop loop loop loop loop",
                "avg_logprob": -0.4,
                "no_speech_prob": 0.1,
                "compression_ratio": 2.9,
            },
        ],
    }
    txt, tel, escalate, _ = parse_and_filter_whisper_response(
        body, engine="groq_whisper_turbo", requested_language="en", prompt_used=prompt
    )
    assert txt == "Where is the Taj Mahal located?"
    assert tel.filtered_segments == 2
    assert escalate is False

    # 2. Genuine high-confidence "Thank you." MUST NOT be discarded
    body_polite = {
        "language": "en",
        "duration": 0.9,
        "text": "Thank you.",
        "segments": [
            {"text": "Thank you.", "avg_logprob": -0.15, "no_speech_prob": 0.03, "compression_ratio": 0.9},
        ],
    }
    txt_polite, tel_polite, _, _ = parse_and_filter_whisper_response(
        body_polite, engine="groq_whisper_turbo", requested_language="en", prompt_used=prompt
    )
    assert txt_polite == "Thank you."
    assert tel_polite.filtered_segments == 0

    # 3. Prompt-echo hallucination must be stripped
    body_echo = {
        "language": "en",
        "duration": 1.2,
        "text": "KAIRO, Groq, ONNX, RAG, Advil, ibuprofen, acetaminophen",
        "segments": [
            {
                "text": "KAIRO, Groq, ONNX, RAG, Advil, ibuprofen, acetaminophen",
                "avg_logprob": -0.35,
                "no_speech_prob": 0.15,
                "compression_ratio": 1.2,
            }
        ],
    }
    txt_echo, tel_echo, _, _ = parse_and_filter_whisper_response(
        body_echo, engine="groq_whisper_turbo", requested_language="en", prompt_used=prompt
    )
    assert txt_echo == ""
    assert tel_echo.filtered_segments == 1

    # 4. Phrase repetition collapsing
    assert clean_transcript("what is the weather what is the weather what is the weather today") == "what is the weather today"


def test_adaptive_stt_tier1_escalation_to_v3_and_cloudflare_fallback() -> None:
    wav = _make_wav(_speech_burst(speech_s=0.8))

    # Case A: Silence gate skips all API calls
    silent_hub = FakeSTTHub()
    s_txt, s_tel = AdaptiveSTTEngine(silent_hub).transcribe(_make_wav(np.zeros(16_000, dtype=np.float32)))
    assert s_txt == ""
    assert s_tel.engine == "local_silence_gate"
    assert len(silent_hub.calls) == 0

    # Case B: High-confidence Tier 1 stays on turbo (1 call only)
    fast_hub = FakeSTTHub(
        turbo_resp={
            "language": "en",
            "duration": 0.8,
            "text": "Where is the Taj Mahal?",
            "segments": [
                {"text": "Where is the Taj Mahal?", "avg_logprob": -0.14, "no_speech_prob": 0.02, "compression_ratio": 1.0}
            ],
        }
    )
    t1_txt, t1_tel = AdaptiveSTTEngine(fast_hub).transcribe(wav, language="en")
    assert t1_txt == "Where is the Taj Mahal?"
    assert t1_tel.engine == "groq_whisper_turbo"
    assert t1_tel.escalated is False
    assert len(fast_hub.calls) == 1

    # Case C: Low-confidence Tier 1 escalates automatically to full whisper-large-v3
    esc_hub = FakeSTTHub(
        turbo_resp={
            "language": "en",
            "duration": 0.8,
            "text": "can I take ad wheel with war fair in",
            "segments": [
                {
                    "text": "can I take ad wheel with war fair in",
                    "avg_logprob": -0.78,
                    "no_speech_prob": 0.25,
                    "compression_ratio": 1.1,
                }
            ],
        },
        v3_resp={
            "language": "en",
            "duration": 0.8,
            "text": "Can I take Advil with Warfarin?",
            "segments": [
                {
                    "text": "Can I take Advil with Warfarin?",
                    "avg_logprob": -0.19,
                    "no_speech_prob": 0.04,
                    "compression_ratio": 1.05,
                }
            ],
        },
    )
    t2_txt, t2_tel = AdaptiveSTTEngine(esc_hub).transcribe(wav, language="en")
    assert t2_txt == "Can I take Advil with Warfarin?"
    assert t2_tel.engine == "groq_whisper_large_v3"
    assert t2_tel.escalated is True
    assert [c["model"] for c in esc_hub.calls] == ["whisper-large-v3-turbo", "whisper-large-v3"]

    # Case D: Groq 429 across both tiers falls back cleanly to Cloudflare Workers AI
    cf_hub = FakeSTTHub(
        turbo_resp=RuntimeError("HTTP 429: rate limit"),
        v3_resp=RuntimeError("HTTP 429: rate limit"),
        cf_resp={"text": "Convert 500 euros to USD.", "transcription_info": {"language": "en"}},
    )
    t3_txt, t3_tel = AdaptiveSTTEngine(cf_hub).transcribe(wav, language="auto")
    assert t3_txt == "Convert 500 euros to USD."
    assert t3_tel.engine == "cloudflare_whisper_turbo"
    assert t3_tel.escalated is True
    assert cf_hub.calls[0]["language"] is None  # auto omits language
    assert cf_hub.calls[-1]["provider"] == "cloudflare"

    # Case E: Oversized upload rejected
    with pytest.raises(OverflowError):
        AdaptiveSTTEngine(fast_hub).transcribe(b"\x00" * (MAX_AUDIO_BYTES + 1))


def test_deepgram_primary_keyterms_and_fallback() -> None:
    from app.audio.stt import build_deepgram_keyterms

    terms = build_deepgram_keyterms(
        kb_titles=["Checkout API 502 OOMKilled", "Campus ADA CART Policy"],
        hint="live camera",
        max_terms=25,
    )
    assert "live camera" in terms
    assert "KAIRO" in terms
    assert any("Checkout" in t for t in terms)

    class FakeDeepgramHub:
        def __init__(self, dg_resp: dict[str, Any] | Exception, turbo_resp: dict[str, Any] | None = None) -> None:
            self._dg = dg_resp
            self._turbo = turbo_resp
            self.dg_calls = 0
            self.groq_calls = 0

        def deepgram_configured(self) -> bool:
            return True

        def call_deepgram_stt(self, audio_bytes: bytes, *, content_type: str, language: str | None, keyterms: list[str] | None) -> dict[str, Any]:
            self.dg_calls += 1
            if isinstance(self._dg, Exception):
                raise self._dg
            return self._dg

        def call_groq_stt_verbose(self, audio_bytes: bytes, **kwargs: Any) -> dict[str, Any]:
            self.groq_calls += 1
            assert self._turbo is not None
            return self._turbo

    wav = _make_wav(_speech_burst(lead_s=0.1, speech_s=0.8, trail_s=0.1))

    # Case 1: Deepgram Nova-3 succeeds and skips Groq
    dg_ok = FakeDeepgramHub({"text": "Check checkout-api status.", "confidence": 0.96, "duration": 0.9, "language": "en"})
    txt, tel = AdaptiveSTTEngine(dg_ok).transcribe(wav, language="en", kb_titles=["checkout-api postmortem"])
    assert txt == "Check checkout-api status."
    assert tel.engine == "deepgram_nova3"
    assert tel.avg_logprob > -0.10
    assert dg_ok.dg_calls == 1 and dg_ok.groq_calls == 0

    # Case 2: Silence gate skips Deepgram completely (0 cloud calls)
    silence = _make_wav(np.zeros(16_000, dtype=np.float32))
    dg_sil = FakeDeepgramHub({"text": "phantom", "confidence": 0.99, "duration": 1.0, "language": "en"})
    stxt, stel = AdaptiveSTTEngine(dg_sil).transcribe(silence, language="en")
    assert stxt == "" and stel.engine == "local_silence_gate"
    assert dg_sil.dg_calls == 0

    # Case 3: Deepgram error falls back cleanly to Groq Whisper Turbo
    dg_fail = FakeDeepgramHub(
        RuntimeError("HTTP 503"),
        turbo_resp={
            "language": "en",
            "duration": 0.8,
            "text": "Fallback transcript.",
            "segments": [{"text": "Fallback transcript.", "avg_logprob": -0.12, "no_speech_prob": 0.02, "compression_ratio": 1.0}],
        },
    )
    ftxt, ftel = AdaptiveSTTEngine(dg_fail).transcribe(wav, language="en")
    assert ftxt == "Fallback transcript."
    assert ftel.engine == "groq_whisper_turbo"
    assert dg_fail.dg_calls == 1 and dg_fail.groq_calls == 1
