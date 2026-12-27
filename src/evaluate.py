"""Evaluation module for Base vs Fine-tuned Hindi Speech-to-Text models.

Computes:
- Word Error Rate (WER) via ``jiwer``
- Character Error Rate (CER) via ``jiwer``
- Substitutions / Deletions / Insertions / Hits breakdown
- Relative WER and CER improvements (%)
- Hindi-specific error category analysis (matras, conjuncts/halant, nukta,
  numerals, Latin/code-mixing, similar-sounding substitutions)
"""

from __future__ import annotations

import csv
import json
import logging
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .preprocessing import normalize_hindi_text

logger = logging.getLogger(__name__)

# Devanagari combining vowel signs (matras) & diacritics
MATRA_RE = re.compile(r"[\u093e-\u094c\u0901-\u0903\u0962\u0963]")
HALANT = "\u094d"
NUKTA = "\u093c"
LATIN_RE = re.compile(r"[a-zA-Z]+")
DIGIT_RE = re.compile(r"[0-9\u0966-\u096f]+")


@dataclass
class MetricResult:
    """WER/CER and alignment summary computed on normalized Hindi text."""

    model_name: str
    num_samples: int
    wer_percent: float
    cer_percent: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    reference_words: int
    reference_chars: int
    inference_time_sec: float = 0.0
    rtf: float = 0.0  # Real-Time Factor = inference_time / total_audio_duration


def compute_asr_metrics(
    references: Sequence[str],
    predictions: Sequence[str],
    *,
    model_name: str = "model",
    normalize: bool = True,
    total_audio_duration_sec: float = 0.0,
    inference_time_sec: float = 0.0,
) -> MetricResult:
    """Compute exact WER and CER percentages using ``jiwer``.

    Both references and predictions undergo identical Hindi normalization when
    ``normalize=True`` so comparison between Base and Fine-tuned models is fair.
    """
    import jiwer

    if len(references) != len(predictions):
        raise ValueError(
            f"Length mismatch: {len(references)} references vs {len(predictions)} predictions."
        )
    if len(references) == 0:
        raise ValueError("Cannot compute metrics on an empty dataset.")

    norm_refs: List[str] = []
    norm_preds: List[str] = []
    for ref, pred in zip(references, predictions):
        if normalize:
            r = normalize_hindi_text(ref, for_evaluation=True)
            p = normalize_hindi_text(pred, for_evaluation=True)
        else:
            r = (ref or "").strip()
            p = (pred or "").strip()
        if not r:
            # Skip samples whose normalized reference is empty so jiwer never divides by zero.
            continue
        norm_refs.append(r)
        norm_preds.append(p)

    if not norm_refs:
        raise ValueError("All normalized reference transcripts are empty.")

    word_out = jiwer.process_words(norm_refs, norm_preds)
    char_wer = jiwer.cer(norm_refs, norm_preds)

    ref_words = int(sum(len(r.split()) for r in norm_refs))
    ref_chars = int(sum(len(r) for r in norm_refs))
    rtf = (
        float(inference_time_sec) / float(total_audio_duration_sec)
        if total_audio_duration_sec > 0
        else 0.0
    )

    return MetricResult(
        model_name=model_name,
        num_samples=len(norm_refs),
        wer_percent=round(float(word_out.wer) * 100.0, 2),
        cer_percent=round(float(char_wer) * 100.0, 2),
        substitutions=int(word_out.substitutions),
        deletions=int(word_out.deletions),
        insertions=int(word_out.insertions),
        hits=int(word_out.hits),
        reference_words=ref_words,
        reference_chars=ref_chars,
        inference_time_sec=round(float(inference_time_sec), 2),
        rtf=round(rtf, 4),
    )


def compute_relative_improvement(base_error: float, finetuned_error: float) -> float:
    """Return relative error reduction in percent (positive = improvement)."""
    if base_error <= 0.0:
        return 0.0
    return round(((base_error - finetuned_error) / base_error) * 100.0, 2)


def _strip_matras_and_diacritics(word: str) -> str:
    return MATRA_RE.sub("", word)


def categorize_hindi_errors(
    references: Sequence[str],
    predictions: Sequence[str],
) -> Dict[str, Any]:
    """Classify word-level mismatches into linguistically meaningful Hindi error buckets.

    Categories:
    - ``matra_or_diacritic``: Same consonant skeleton after stripping matras/anusvara/chandrabindu.
    - ``nukta_variant``: Matches once nukta (U+093C) is removed.
    - ``conjunct_or_halant``: Difference involves halant/virama (U+094D) ligatures.
    - ``numeral_mismatch``: Reference or hypothesis token contains digits.
    - ``code_mixing_latin``: Reference or hypothesis token contains Latin characters.
    - ``other_substitution``: Lexical / acoustic substitution not in the above classes.
    - ``deletion`` / ``insertion``: Omitted or hallucinated words.
    """
    import jiwer

    counts = {
        "matra_or_diacritic": 0,
        "nukta_variant": 0,
        "conjunct_or_halant": 0,
        "numeral_mismatch": 0,
        "code_mixing_latin": 0,
        "other_substitution": 0,
        "deletion": 0,
        "insertion": 0,
    }
    examples: Dict[str, List[Dict[str, str]]] = {k: [] for k in counts}

    for ref_raw, pred_raw in zip(references, predictions):
        ref = normalize_hindi_text(ref_raw, for_evaluation=True)
        pred = normalize_hindi_text(pred_raw, for_evaluation=True)
        if not ref:
            continue
        out = jiwer.process_words(ref, pred)
        ref_words = ref.split()
        hyp_words = pred.split()

        for chunk in out.alignments[0]:
            if chunk.type == "equal":
                continue
            if chunk.type == "delete":
                for r_idx in range(chunk.ref_start_idx, chunk.ref_end_idx):
                    counts["deletion"] += 1
                    if len(examples["deletion"]) < 5:
                        examples["deletion"].append({"ref": ref_words[r_idx], "hyp": "<DEL>"})
            elif chunk.type == "insert":
                for h_idx in range(chunk.hyp_start_idx, chunk.hyp_end_idx):
                    counts["insertion"] += 1
                    if len(examples["insertion"]) < 5:
                        examples["insertion"].append({"ref": "<INS>", "hyp": hyp_words[h_idx]})
            elif chunk.type == "substitute":
                r_span = ref_words[chunk.ref_start_idx : chunk.ref_end_idx]
                h_span = hyp_words[chunk.hyp_start_idx : chunk.hyp_end_idx]
                for r_w, h_w in zip(r_span, h_span):
                    if DIGIT_RE.search(r_w) or DIGIT_RE.search(h_w):
                        cat = "numeral_mismatch"
                    elif LATIN_RE.search(r_w) or LATIN_RE.search(h_w):
                        cat = "code_mixing_latin"
                    elif r_w.replace(NUKTA, "") == h_w.replace(NUKTA, ""):
                        cat = "nukta_variant"
                    elif (HALANT in r_w or HALANT in h_w) and (
                        r_w.replace(HALANT, "") == h_w.replace(HALANT, "")
                        or _strip_matras_and_diacritics(r_w).replace(HALANT, "")
                        == _strip_matras_and_diacritics(h_w).replace(HALANT, "")
                    ):
                        cat = "conjunct_or_halant"
                    elif _strip_matras_and_diacritics(r_w) == _strip_matras_and_diacritics(h_w):
                        cat = "matra_or_diacritic"
                    else:
                        cat = "other_substitution"
                    counts[cat] += 1
                    if len(examples[cat]) < 5:
                        examples[cat].append({"ref": r_w, "hyp": h_w})
                # Account for uneven span lengths within substitution chunks
                if len(r_span) > len(h_span):
                    counts["deletion"] += len(r_span) - len(h_span)
                elif len(h_span) > len(r_span):
                    counts["insertion"] += len(h_span) - len(r_span)

    return {"counts": counts, "examples": examples}


def transcribe_batch_whisper(
    model: Any,
    processor: Any,
    audio_arrays: Sequence[np.ndarray],
    *,
    sampling_rate: int = 16000,
    language: str = "hi",
    task: str = "transcribe",
    batch_size: int = 8,
    max_new_tokens: int = 225,
    num_beams: int = 1,
    device: Optional[str] = None,
) -> Tuple[List[str], float]:
    """Run batched Whisper generation identically across base and fine-tuned models."""
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval()
    model.to(device)

    # Clear legacy forced_decoder_ids conflicts across transformers 4.x and 5.x
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.language = language
        model.generation_config.task = task

    predictions: List[str] = []
    t0 = time.perf_counter()

    with torch.no_grad():
        for start in range(0, len(audio_arrays), batch_size):
            batch_audio = list(audio_arrays[start : start + batch_size])
            inputs = processor.feature_extractor(
                batch_audio,
                sampling_rate=sampling_rate,
                return_tensors="pt",
            )
            input_features = inputs.input_features.to(device)
            if next(model.parameters()).dtype == torch.float16:
                input_features = input_features.half()

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "num_beams": num_beams,
                "language": language,
                "task": task,
            }
            try:
                predicted_ids = model.generate(input_features, **gen_kwargs)
            except TypeError:
                # Fallback for older transformers versions requiring forced_decoder_ids
                forced_ids = processor.get_decoder_prompt_ids(language=language, task=task)
                predicted_ids = model.generate(
                    input_features,
                    forced_decoder_ids=forced_ids,
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                )

            decoded = processor.tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)
            predictions.extend(decoded)

    elapsed = time.perf_counter() - t0
    return predictions, elapsed


def save_comparison_artifacts(
    references: Sequence[str],
    base_predictions: Sequence[str],
    finetuned_predictions: Optional[Sequence[str]],
    base_metrics: MetricResult,
    finetuned_metrics: Optional[MetricResult],
    results_dir: str | Path = "results",
    record_ids: Optional[Sequence[str]] = None,
    durations: Optional[Sequence[float]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Path]:
    """Persist ``metrics.json`` and ``comparison.csv`` with full per-utterance auditability."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    comparison_csv = out_dir / "comparison.csv"
    with comparison_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        header = ["id", "duration_sec", "reference", "reference_norm", "base_prediction", "base_norm", "base_wer"]
        if finetuned_predictions is not None:
            header += ["finetuned_prediction", "finetuned_norm", "finetuned_wer", "wer_delta"]
        writer.writerow(header)

        import jiwer

        for i, (ref, base_p) in enumerate(zip(references, base_predictions)):
            rid = record_ids[i] if record_ids is not None else str(i)
            dur = round(float(durations[i]), 3) if durations is not None else ""
            rn = normalize_hindi_text(ref, for_evaluation=True)
            bn = normalize_hindi_text(base_p, for_evaluation=True)
            b_wer = round(jiwer.wer(rn, bn) * 100.0, 2) if rn else 0.0
            row = [rid, dur, ref, rn, base_p, bn, b_wer]
            if finetuned_predictions is not None:
                ft_p = finetuned_predictions[i]
                fn = normalize_hindi_text(ft_p, for_evaluation=True)
                f_wer = round(jiwer.wer(rn, fn) * 100.0, 2) if rn else 0.0
                row += [ft_p, fn, f_wer, round(b_wer - f_wer, 2)]
            writer.writerow(row)

    payload: Dict[str, Any] = {
        "metadata": metadata or {},
        "base_model": asdict(base_metrics),
        "base_error_analysis": categorize_hindi_errors(references, base_predictions),
    }
    if finetuned_metrics is not None and finetuned_predictions is not None:
        payload["finetuned_model"] = asdict(finetuned_metrics)
        payload["finetuned_error_analysis"] = categorize_hindi_errors(references, finetuned_predictions)
        payload["relative_improvement"] = {
            "wer_relative_reduction_percent": compute_relative_improvement(
                base_metrics.wer_percent, finetuned_metrics.wer_percent
            ),
            "cer_relative_reduction_percent": compute_relative_improvement(
                base_metrics.cer_percent, finetuned_metrics.cer_percent
            ),
            "wer_absolute_points": round(base_metrics.wer_percent - finetuned_metrics.wer_percent, 2),
            "cer_absolute_points": round(base_metrics.cer_percent - finetuned_metrics.cer_percent, 2),
        }

    metrics_json = out_dir / "metrics.json"
    metrics_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"metrics_json": metrics_json, "comparison_csv": comparison_csv}
