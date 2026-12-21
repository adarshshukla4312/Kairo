"""Audio conditioning and adaptive multi-tier speech-to-text package."""
from __future__ import annotations

from app.audio.stt import (
    MAX_AUDIO_BYTES,
    AdaptiveSTTEngine,
    ConditionedAudio,
    build_stt_prompt,
    condition_wav_for_whisper,
    detect_audio_format,
    parse_and_filter_whisper_response,
)

__all__ = [
    "AdaptiveSTTEngine",
    "ConditionedAudio",
    "MAX_AUDIO_BYTES",
    "build_stt_prompt",
    "condition_wav_for_whisper",
    "detect_audio_format",
    "parse_and_filter_whisper_response",
]
