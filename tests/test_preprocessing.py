"""Unit tests for audio and Hindi Devanagari preprocessing."""

import io
import math
import numpy as np
import pytest
import soundfile as sf

from src.preprocessing import (
    TARGET_SAMPLE_RATE,
    compute_audio_fingerprint,
    is_valid_audio,
    is_valid_transcription,
    load_audio,
    normalize_hindi_text,
    resample_audio,
    to_mono,
)


def test_to_mono_handles_stereo_both_layouts():
    stereo_ch_last = np.ones((1600, 2), dtype=np.float32) * np.array([0.2, 0.6], dtype=np.float32)
    mono = to_mono(stereo_ch_last)
    assert mono.shape == (1600,)
    assert np.allclose(mono, 0.4, atol=1e-5)

    stereo_ch_first = stereo_ch_last.T
    mono2 = to_mono(stereo_ch_first)
    assert mono2.shape == (1600,)
    assert np.allclose(mono2, 0.4, atol=1e-5)


def test_resample_audio_16khz():
    orig_sr = 48000
    t = np.linspace(0, 1.0, orig_sr, endpoint=False)
    sine = 0.5 * np.sin(2 * math.pi * 440.0 * t).astype(np.float32)
    resampled = resample_audio(sine, orig_sr, TARGET_SAMPLE_RATE)
    assert resampled.shape[0] == TARGET_SAMPLE_RATE
    assert resampled.dtype == np.float32


def test_load_audio_from_wav_bytes():
    sr = 24000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    wave = (0.3 * np.sin(2 * math.pi * 300.0 * t)).astype(np.float32)
    stereo = np.stack([wave, wave], axis=1)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, format="WAV")
    sample = load_audio(buf.getvalue(), target_sr=TARGET_SAMPLE_RATE)
    assert sample.sampling_rate == TARGET_SAMPLE_RATE
    assert sample.array.ndim == 1
    assert abs(sample.duration_sec - 1.0) < 0.02
    ok, reason = is_valid_audio(sample)
    assert ok is True and reason == "ok"


def test_invalid_audio_detection():
    # Empty bytes should raise ValueError
    with pytest.raises(ValueError):
        load_audio(b"")

    # Corrupted bytes should raise ValueError
    with pytest.raises(ValueError):
        load_audio(b"not a valid audio file header")

    # Silent audio rejected by is_valid_audio
    sr = TARGET_SAMPLE_RATE
    silent = np.zeros(sr, dtype=np.float32)
    sample = load_audio((silent, sr), target_sr=sr)
    ok, reason = is_valid_audio(sample)
    assert ok is False and reason == "silent_audio"

    # Too short audio rejected
    short = np.ones(100, dtype=np.float32) * 0.2
    sample_short = load_audio((short, sr), target_sr=sr)
    ok_s, reason_s = is_valid_audio(sample_short, min_duration_sec=0.5)
    assert ok_s is False and reason_s == "too_short"


def test_hindi_text_normalization_preserves_matras_and_conjuncts():
    raw = "  नमस्ते\u200d भारत!  क्या   आप\u200c तैयार\ufeff हैं?  "
    train_norm = normalize_hindi_text(raw, for_evaluation=False, preserve_punctuation=True)
    assert "नमस्ते" in train_norm
    assert "क्या" in train_norm  # conjunct preserved
    assert "तैयार" in train_norm  # matras preserved
    assert "!" in train_norm and "?" in train_norm
    assert "\u200d" not in train_norm and "\u200c" not in train_norm and "\ufeff" not in train_norm

    eval_norm = normalize_hindi_text("आज का मौसम अच्छा है।", for_evaluation=True)
    assert eval_norm == "आज का मौसम अच्छा है"
    assert "।" not in eval_norm


def test_hindi_digits_and_latin_code_mixing():
    mixed = "मेरे पास २५ (25) AI मॉडल हैं।"
    eval_norm = normalize_hindi_text(mixed, for_evaluation=True)
    assert "25 25 ai" in eval_norm
    assert is_valid_transcription(eval_norm) is True
    assert is_valid_transcription("   । , !  ") is False


def test_audio_fingerprint_deterministic():
    wave = np.sin(np.linspace(0, 10, 16000)).astype(np.float32)
    fp1 = compute_audio_fingerprint(wave, 16000)
    # Identical waveform (including float64->float32 cast) produces the exact same SHA-256
    fp2 = compute_audio_fingerprint(wave.astype(np.float64), 16000)
    fp3 = compute_audio_fingerprint(-wave, 16000)
    assert fp1 == fp2
    assert fp1 != fp3
