"""Dataset download, inspection, deduplication, splitting, and leakage verification.

Primary dataset: Google FLEURS Hindi (hi_in) via Hugging Face auto-converted
Parquet shards (CC BY 4.0, Conneau et al. 2022, arXiv:2205.12446).

Using the official Parquet URLs guarantees compatibility across all versions of
``datasets`` and ``pyarrow`` without relying on deprecated Python loading scripts.
"""

from __future__ import annotations

import json
import logging
import random
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq

from .preprocessing import (
    MIN_DURATION_SEC,
    MAX_DURATION_SEC,
    TARGET_SAMPLE_RATE,
    compute_audio_fingerprint,
    is_valid_audio,
    is_valid_transcription,
    load_audio,
    normalize_for_dedup,
    normalize_hindi_text,
)

logger = logging.getLogger(__name__)

FLEURS_HI_PARQUET_URLS: Dict[str, str] = {
    "train": "https://huggingface.co/datasets/google/fleurs/resolve/refs%2Fconvert%2Fparquet/hi_in/train/0000.parquet",
    "validation": "https://huggingface.co/datasets/google/fleurs/resolve/refs%2Fconvert%2Fparquet/hi_in/validation/0000.parquet",
    "test": "https://huggingface.co/datasets/google/fleurs/resolve/refs%2Fconvert%2Fparquet/hi_in/test/0000.parquet",
}


@dataclass
class CleanRecord:
    """Lightweight metadata record referencing a validated utterance."""

    record_id: str
    split: str
    parquet_path: str
    row_index: int
    transcription: str
    raw_transcription: str
    duration_sec: float
    sampling_rate: int
    audio_fingerprint: str
    text_dedup_key: str
    gender: Optional[str] = None
    source_split: str = ""


def download_fleurs_hindi(
    cache_dir: str | Path = "data_cache/fleurs_hi_in",
    splits: Sequence[str] = ("train", "validation", "test"),
    force: bool = False,
) -> Dict[str, Path]:
    """Download Google FLEURS Hindi parquet splits to ``cache_dir`` if missing."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    result: Dict[str, Path] = {}

    for split in splits:
        if split not in FLEURS_HI_PARQUET_URLS:
            raise ValueError(f"Unsupported FLEURS split '{split}'. Choose from {list(FLEURS_HI_PARQUET_URLS)}.")
        dest = cache_path / f"{split}.parquet"
        if dest.exists() and dest.stat().st_size > 1024 and not force:
            logger.info("Using cached %s (%0.2f MB)", dest, dest.stat().st_size / 1e6)
            result[split] = dest
            continue

        url = FLEURS_HI_PARQUET_URLS[split]
        tmp = dest.with_suffix(".parquet.part")
        logger.info("Downloading FLEURS hi_in '%s' from %s ...", split, url)
        urllib.request.urlretrieve(url, str(tmp))
        tmp.replace(dest)
        logger.info("Saved %s (%0.2f MB)", dest, dest.stat().st_size / 1e6)
        result[split] = dest

    return result


def inspect_and_clean_split(
    parquet_path: str | Path,
    split_name: str,
    *,
    target_sr: int = TARGET_SAMPLE_RATE,
    min_duration_sec: float = MIN_DURATION_SEC,
    max_duration_sec: float = MAX_DURATION_SEC,
    max_samples: Optional[int] = None,
    deduplicate: bool = True,
    preserve_punctuation: bool = True,
) -> Tuple[List[CleanRecord], Dict[str, Any]]:
    """Validate audio & text integrity of a FLEURS parquet shard without storing waveforms in RAM."""
    path = Path(parquet_path)
    table = pq.read_table(path)
    num_rows = table.num_rows
    if max_samples is not None:
        num_rows = min(num_rows, int(max_samples))

    records: List[CleanRecord] = []
    seen_fps: set[str] = set()
    drop_reasons: Dict[str, int] = {
        "decode_error": 0,
        "empty_audio": 0,
        "non_finite_samples": 0,
        "too_short": 0,
        "too_long": 0,
        "silent_audio": 0,
        "empty_transcription": 0,
        "duplicate_audio": 0,
    }

    col_names = set(table.column_names)
    audio_col = table["audio"]
    id_col = table["id"] if "id" in col_names else None
    raw_col = table["raw_transcription"] if "raw_transcription" in col_names else None
    trans_col = table["transcription"] if "transcription" in col_names else raw_col
    gender_col = table["gender"] if "gender" in col_names else None

    for idx in range(num_rows):
        raw_text = str(raw_col[idx].as_py()) if raw_col is not None else ""
        trans_text = str(trans_col[idx].as_py()) if trans_col is not None else raw_text
        # Prefer raw_transcription for preserving natural Hindi punctuation & casing during training;
        # fall back to normalized transcription if empty.
        chosen_raw = raw_text.strip() if raw_text and raw_text.strip() else trans_text.strip()
        cleaned_text = normalize_hindi_text(
            chosen_raw,
            for_evaluation=False,
            preserve_punctuation=preserve_punctuation,
        )
        if not is_valid_transcription(cleaned_text):
            drop_reasons["empty_transcription"] += 1
            continue

        audio_entry = audio_col[idx].as_py()
        audio_bytes = audio_entry.get("bytes") if isinstance(audio_entry, dict) else None
        if not audio_bytes:
            drop_reasons["decode_error"] += 1
            continue

        try:
            sample = load_audio(audio_bytes, target_sr=target_sr)
        except Exception:
            drop_reasons["decode_error"] += 1
            continue

        ok, reason = is_valid_audio(
            sample,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
        )
        if not ok:
            drop_reasons[reason] = drop_reasons.get(reason, 0) + 1
            continue

        fp = compute_audio_fingerprint(sample.array, sample.sampling_rate)
        if deduplicate and fp in seen_fps:
            drop_reasons["duplicate_audio"] += 1
            continue
        seen_fps.add(fp)

        rec_id = str(id_col[idx].as_py()) if id_col is not None else f"{split_name}_{idx}"
        gender_val = None
        if gender_col is not None:
            g = gender_col[idx].as_py()
            if g is not None:
                gender_val = str(g)

        records.append(
            CleanRecord(
                record_id=rec_id,
                split=split_name,
                parquet_path=str(path),
                row_index=idx,
                transcription=cleaned_text,
                raw_transcription=chosen_raw,
                duration_sec=sample.duration_sec,
                sampling_rate=sample.sampling_rate,
                audio_fingerprint=fp,
                text_dedup_key=normalize_for_dedup(cleaned_text),
                gender=gender_val,
                source_split=split_name,
            )
        )

    durations = [r.duration_sec for r in records]
    stats: Dict[str, Any] = {
        "split": split_name,
        "raw_rows_inspected": num_rows,
        "kept_rows": len(records),
        "dropped_rows": num_rows - len(records),
        "drop_reasons": drop_reasons,
        "total_duration_hours": round(sum(durations) / 3600.0, 4) if durations else 0.0,
        "mean_duration_sec": round(float(np.mean(durations)), 3) if durations else 0.0,
        "median_duration_sec": round(float(np.median(durations)), 3) if durations else 0.0,
        "min_duration_sec": round(float(np.min(durations)), 3) if durations else 0.0,
        "max_duration_sec": round(float(np.max(durations)), 3) if durations else 0.0,
        "unique_transcripts": len({r.text_dedup_key for r in records}),
    }
    return records, stats


def split_records_80_10_10(
    records: Sequence[CleanRecord],
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> Dict[str, List[CleanRecord]]:
    """Deterministic, group-aware 80/10/10 split grouping identical transcripts together.

    Grouping by ``text_dedup_key`` prevents the same sentence read by different
    speakers from leaking across train, validation, and test splits.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0.")

    # Group by canonical sentence text so duplicate prompts never span splits.
    groups: Dict[str, List[CleanRecord]] = {}
    for rec in records:
        groups.setdefault(rec.text_dedup_key, []).append(rec)

    rng = random.Random(seed)
    group_keys = list(groups.keys())
    rng.shuffle(group_keys)

    total = len(records)
    target_train = int(round(total * train_ratio))
    target_val = int(round(total * val_ratio))

    splits: Dict[str, List[CleanRecord]] = {"train": [], "validation": [], "test": []}
    for key in group_keys:
        items = groups[key]
        if len(splits["train"]) < target_train:
            target_split = "train"
        elif len(splits["validation"]) < target_val:
            target_split = "validation"
        else:
            target_split = "test"
        for item in items:
            splits[target_split].append(
                CleanRecord(**{**asdict(item), "split": target_split})
            )

    return splits


def verify_no_leakage(splits: Dict[str, Sequence[CleanRecord]]) -> Dict[str, Any]:
    """Check audio fingerprint and transcript overlap across all split pairs."""
    split_names = list(splits.keys())
    audio_fps = {s: {r.audio_fingerprint for r in splits[s]} for s in split_names}
    text_keys = {s: {r.text_dedup_key for r in splits[s]} for s in split_names}

    audio_overlap: Dict[str, int] = {}
    text_overlap: Dict[str, int] = {}
    for i, a in enumerate(split_names):
        for b in split_names[i + 1 :]:
            pair = f"{a}_vs_{b}"
            audio_overlap[pair] = len(audio_fps[a] & audio_fps[b])
            text_overlap[pair] = len(text_keys[a] & text_keys[b])

    has_audio_leakage = any(v > 0 for v in audio_overlap.values())
    return {
        "audio_fingerprint_overlap": audio_overlap,
        "transcript_overlap": text_overlap,
        "audio_leakage_detected": has_audio_leakage,
    }


def remove_cross_split_audio_duplicates(
    splits: Dict[str, List[CleanRecord]],
    priority: Sequence[str] = ("test", "validation", "train"),
) -> Tuple[Dict[str, List[CleanRecord]], int]:
    """Drop any audio fingerprint from lower-priority splits if already in a higher-priority split."""
    seen: set[str] = set()
    cleaned: Dict[str, List[CleanRecord]] = {}
    removed = 0
    for split in priority:
        if split not in splits:
            continue
        kept: List[CleanRecord] = []
        for rec in splits[split]:
            if rec.audio_fingerprint in seen:
                removed += 1
                continue
            seen.add(rec.audio_fingerprint)
            kept.append(rec)
        cleaned[split] = kept
    return cleaned, removed


def load_audio_for_record(record: CleanRecord, cached_tables: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Fetch and resample a single record's audio from its source Parquet file."""
    if cached_tables is not None and record.parquet_path in cached_tables:
        table = cached_tables[record.parquet_path]
    else:
        table = pq.read_table(record.parquet_path, columns=["audio"])
        if cached_tables is not None:
            cached_tables[record.parquet_path] = table
    audio_entry = table["audio"][record.row_index].as_py()
    sample = load_audio(audio_entry["bytes"], target_sr=record.sampling_rate)
    return sample.array


def save_manifest_json(splits: Dict[str, Sequence[CleanRecord]], path: str | Path) -> Path:
    """Save clean split manifests to JSON (lightweight, reproducible, no raw audio)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {split: [asdict(r) for r in recs] for split, recs in splits.items()}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_manifest_json(path: str | Path) -> Dict[str, List[CleanRecord]]:
    """Load split manifests previously created by ``save_manifest_json``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {split: [CleanRecord(**item) for item in items] for split, items in data.items()}
