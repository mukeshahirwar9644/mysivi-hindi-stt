"""Audio and Hindi Devanagari text preprocessing pipeline.

Designed so that both baseline and fine-tuned models receive identical
audio conditioning (16 kHz mono float32) and identical Unicode/text
normalization prior to WER/CER computation.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16000
MIN_DURATION_SEC = 0.5
MAX_DURATION_SEC = 30.0

# Zero-width formatting characters and BOM commonly introduced in web/crowd text.
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\ufeff\u00ad]")
# Collapse any Unicode whitespace run into a single ASCII space.
WHITESPACE_RE = re.compile(r"\s+")
# Devanagari punctuation (danda, double danda, abbreviation sign) plus ASCII/Unicode punctuation.
PUNCT_EVAL_RE = re.compile(
    r"[\u0964\u0965\u0970.,!?;:\"'`~()\[\]{}<>/\\|@#$%^&*_+=—–\-…]+"
)
# Characters permitted in Hindi transcripts (Devanagari block + Devanagari Extended,
# Latin/digits for code-mixing & numerals, basic punctuation, spaces).
INVALID_CHAR_RE = re.compile(
    r"[^\u0900-\u097F\uA8E0-\uA8FFa-zA-Z0-9\s.,!?;:\"'()\-\u0964\u0965]"
)
# At least one Devanagari letter/vowel/consonant or alphanumeric char must remain.
HAS_CONTENT_RE = re.compile(r"[\u0904-\u0939\u0950\u0958-\u0961\u0972-\u097Fa-zA-Z0-9]")

# Map legacy/variant Devanagari characters & punctuation equivalents to canonical forms.
CHAR_CANON_MAP = str.maketrans(
    {
        "\u0964": "\u0964",  # Keep danda canonical
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": " ",
        "\u00a0": " ",
        # Standardize Devanagari digits? Keep ASCII/Devanagari as-is during training;
        # normalize Devanagari digits (०-९) to ASCII (0-9) ONLY in evaluation?
        # We handle Devanagari digit harmonization carefully below.
    }
)

DEVANAGARI_DIGITS_MAP = str.maketrans("०१२३४५६७८९", "0123456789")


@dataclass
class AudioSample:
    """Standardized audio container."""

    array: np.ndarray  # 1-D float32 mono waveform
    sampling_rate: int
    duration_sec: float


def to_mono(waveform: np.ndarray) -> np.ndarray:
    """Convert a 1-D or 2-D waveform to 1-D mono float32."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 0:
        raise ValueError("Audio array must have at least 1 dimension.")
    if arr.ndim == 2:
        # Handle both (samples, channels) from soundfile and (channels, samples)
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    elif arr.ndim > 2:
        raise ValueError(f"Unsupported audio array shape: {arr.shape}")
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr.astype(np.float32, copy=False)


def resample_audio(
    waveform: np.ndarray, orig_sr: int, target_sr: int = TARGET_SAMPLE_RATE
) -> np.ndarray:
    """Resample 1-D waveform using anti-aliased polyphase filtering."""
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Invalid sampling rates: orig_sr={orig_sr}, target_sr={target_sr}")
    arr = to_mono(waveform)
    if orig_sr == target_sr or arr.size == 0:
        return arr
    divisor = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // divisor
    down = int(orig_sr) // divisor
    resampled = resample_poly(arr, up, down).astype(np.float32)
    max_abs = float(np.max(np.abs(resampled))) if resampled.size else 0.0
    if max_abs > 1.0:
        resampled = resampled / max_abs
    return resampled


def load_audio(
    source: Union[str, Path, bytes, io.BytesIO, Tuple[np.ndarray, int]],
    target_sr: int = TARGET_SAMPLE_RATE,
) -> AudioSample:
    """Load audio from a file path, raw bytes, BytesIO, or (array, sr) tuple.

    Converts to mono float32 and resamples to ``target_sr`` (default 16 kHz).
    """
    if isinstance(source, tuple) and len(source) == 2:
        raw_audio, orig_sr = source
        mono = resample_audio(raw_audio, int(orig_sr), target_sr)
    elif isinstance(source, (bytes, bytearray)):
        if len(source) == 0:
            raise ValueError("Audio bytes buffer is empty.")
        try:
            data, orig_sr = sf.read(io.BytesIO(source), dtype="float32", always_2d=False)
        except Exception as exc:
            raise ValueError(f"Failed to decode audio bytes: {exc}") from exc
        mono = resample_audio(data, int(orig_sr), target_sr)
    elif isinstance(source, io.BytesIO):
        try:
            source.seek(0)
            data, orig_sr = sf.read(source, dtype="float32", always_2d=False)
        except Exception as exc:
            raise ValueError(f"Failed to decode audio stream: {exc}") from exc
        mono = resample_audio(data, int(orig_sr), target_sr)
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Audio file is empty: {path}")
        try:
            data, orig_sr = sf.read(str(path), dtype="float32", always_2d=False)
        except Exception as sf_exc:
            # Optional fallback to librosa if installed (e.g., m4a/webm via ffmpeg)
            try:
                import librosa

                data, orig_sr = librosa.load(str(path), sr=target_sr, mono=True)
            except Exception as lib_exc:
                raise ValueError(
                    f"Unsupported or corrupted audio file '{path}': {sf_exc}"
                ) from lib_exc
        mono = resample_audio(data, int(orig_sr), target_sr)

    if mono.size == 0:
        raise ValueError("Decoded audio contains zero samples.")
    duration_sec = float(mono.shape[0]) / float(target_sr)
    return AudioSample(array=mono, sampling_rate=target_sr, duration_sec=duration_sec)


def is_valid_audio(
    sample: AudioSample,
    min_duration_sec: float = MIN_DURATION_SEC,
    max_duration_sec: float = MAX_DURATION_SEC,
    min_rms: float = 1e-5,
) -> Tuple[bool, str]:
    """Validate duration, finiteness, and non-silence of a preprocessed audio sample."""
    if sample.array.size == 0:
        return False, "empty_audio"
    if not np.all(np.isfinite(sample.array)):
        return False, "non_finite_samples"
    if sample.duration_sec < min_duration_sec:
        return False, "too_short"
    if sample.duration_sec > max_duration_sec:
        return False, "too_long"
    rms = float(np.sqrt(np.mean(np.square(sample.array))))
    if rms < min_rms:
        return False, "silent_audio"
    return True, "ok"


def normalize_hindi_text(
    text: Optional[str],
    *,
    for_evaluation: bool = False,
    remove_zero_width: bool = True,
    preserve_punctuation: bool = True,
    lowercase_latin: bool = True,
    normalize_devanagari_digits: bool = False,
) -> str:
    """Normalize Hindi (Devanagari + code-mixed English) text safely.

    Crucially, this preserves all Hindi vowel signs (matras), virama/halant,
    anusvara, chandrabindu, visarga, nukta combinations, and conjuncts.
    Unlike Whisper's aggressive English-centric BasicTextNormalizer, it does
    NOT strip Devanagari combining marks!

    Parameters
    ----------
    text:
        Raw transcription string.
    for_evaluation:
        If True, strips punctuation (including Devanagari danda/double danda),
        lowercases embedded Latin words, and collapses whitespace so WER/CER
        reflect lexical/orthographic accuracy rather than punctuation style.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)

    # 1. Canonical Unicode composition (NFC) keeps combining marks ordered reliably.
    normalized = unicodedata.normalize("NFC", text)

    # 2. Remove invisible zero-width joiners/BOM/soft-hyphens.
    if remove_zero_width:
        normalized = ZERO_WIDTH_RE.sub("", normalized)

    # 3. Remove remaining control/format characters (categories Cc, Cf).
    normalized = "".join(
        ch for ch in normalized if unicodedata.category(ch) not in ("Cc", "Cf") or ch in ("\n", "\t", " ")
    )

    # 4. Harmonize typographic quotes/dashes/non-breaking spaces.
    normalized = normalized.translate(CHAR_CANON_MAP)

    # 5. Optional Devanagari digit harmonization (e.g., ४२ -> 42) when scoring.
    if normalize_devanagari_digits or for_evaluation:
        normalized = normalized.translate(DEVANAGARI_DIGITS_MAP)

    # 6. Strip stray invalid symbols while keeping Devanagari, Latin, digits, and allowed punct.
    normalized = INVALID_CHAR_RE.sub(" ", normalized)

    # 7. Punctuation handling: preserved for training (teaches Whisper proper Hindi
    #    sentence punctuation including danda); stripped symmetrically during eval.
    if for_evaluation or not preserve_punctuation:
        normalized = PUNCT_EVAL_RE.sub(" ", normalized)

    # 8. Lowercase embedded Latin words (Devanagari is unicameral, so unaffected).
    if lowercase_latin and (for_evaluation or not preserve_punctuation):
        normalized = normalized.lower()

    # 9. Collapse whitespace and trim.
    normalized = WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def is_valid_transcription(text: str, min_chars: int = 1) -> bool:
    """Return True if normalized Hindi transcription has meaningful linguistic content."""
    if not text or len(text) < min_chars:
        return False
    return bool(HAS_CONTENT_RE.search(text))


def compute_audio_fingerprint(waveform: np.ndarray, sampling_rate: int = TARGET_SAMPLE_RATE) -> str:
    """Compute a deterministic SHA-256 fingerprint for exact/near-exact audio deduplication."""
    arr = np.asarray(waveform, dtype=np.float32)
    # Quantize to 16-bit PCM to stay invariant to tiny float rounding differences.
    pcm16 = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    hasher = hashlib.sha256()
    hasher.update(str(int(sampling_rate)).encode("ascii"))
    hasher.update(pcm16.tobytes())
    return hasher.hexdigest()


def normalize_for_dedup(text: str) -> str:
    """Canonical form used strictly for duplicate/near-duplicate transcript checks."""
    return normalize_hindi_text(text, for_evaluation=True, normalize_devanagari_digits=True)


def build_whisper_data_collator(processor: Any, decoder_start_token_id: int) -> Any:
    """Return a Whisper Seq2Seq data collator compatible with Transformers 4.x & 5.x."""
    import torch

    @dataclass
    class DataCollatorSpeechSeq2SeqWithPadding:
        processor: Any
        decoder_start_token_id: int

        def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
            input_features = [{"input_features": feature["input_features"]} for feature in features]
            batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

            label_features = [{"input_ids": feature["labels"]} for feature in features]
            labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

            # Mask padding tokens with -100 so they are ignored by CrossEntropyLoss.
            labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

            # Strip leading BOS token if already appended during tokenization.
            if labels.size(1) > 0 and (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
                labels = labels[:, 1:]

            batch["labels"] = labels
            return batch

    return DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=decoder_start_token_id,
    )
