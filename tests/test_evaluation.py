"""Unit tests for WER/CER evaluation, Hindi error categorization, and split leakage checks."""

from src.data_loader import (
    CleanRecord,
    remove_cross_split_audio_duplicates,
    split_records_80_10_10,
    verify_no_leakage,
)
from src.evaluate import (
    categorize_hindi_errors,
    compute_asr_metrics,
    compute_relative_improvement,
)


def test_compute_asr_metrics_exact_match_and_errors():
    refs = ["आज मौसम बहुत अच्छा है।", "भारत एक महान देश है।"]
    preds = ["आज मौसम बहुत अच्छा है", "भारत एक महान देश है"]
    perfect = compute_asr_metrics(refs, preds, model_name="perfect")
    assert perfect.wer_percent == 0.0
    assert perfect.cer_percent == 0.0
    assert perfect.substitutions == 0
    assert perfect.deletions == 0
    assert perfect.insertions == 0

    noisy_preds = ["आज मोसम बहुत अच्छा है", "भारत महान देश है"]
    noisy = compute_asr_metrics(refs, noisy_preds, model_name="noisy")
    assert noisy.wer_percent > 0.0
    assert noisy.cer_percent > 0.0
    assert noisy.substitutions == 1
    assert noisy.deletions == 1


def test_relative_improvement_math():
    assert compute_relative_improvement(40.0, 20.0) == 50.0
    assert compute_relative_improvement(25.0, 30.0) == -20.0
    assert compute_relative_improvement(0.0, 10.0) == 0.0


def test_categorize_hindi_errors():
    refs = ["किताब पढ़ना ज़रूरी है 2024 AI में"]
    preds = ["कताब पढ़ना जरूरी है 2025 A.I. में"]
    analysis = categorize_hindi_errors(refs, preds)
    counts = analysis["counts"]
    assert counts["matra_or_diacritic"] >= 1  # किताब vs कताब
    assert counts["nukta_variant"] >= 1  # ज़रूरी vs जरूरी
    assert counts["numeral_mismatch"] >= 1  # 2024 vs 2025
    assert counts["code_mixing_latin"] >= 1  # ai vs a i


def _make_record(i: int, fp: str, text_key: str) -> CleanRecord:
    return CleanRecord(
        record_id=str(i),
        split="train",
        parquet_path="dummy.parquet",
        row_index=i,
        transcription=text_key,
        raw_transcription=text_key,
        duration_sec=3.0,
        sampling_rate=16000,
        audio_fingerprint=fp,
        text_dedup_key=text_key,
    )


def test_split_80_10_10_and_leakage_prevention():
    records = [_make_record(i, f"fp_{i}", f"sentence_{i}") for i in range(100)]
    splits = split_records_80_10_10(records, 0.80, 0.10, 0.10, seed=42)
    assert len(splits["train"]) == 80
    assert len(splits["validation"]) == 10
    assert len(splits["test"]) == 10
    report = verify_no_leakage(splits)
    assert report["audio_leakage_detected"] is False
    assert all(v == 0 for v in report["transcript_overlap"].values())


def test_cross_split_audio_dedup_prioritizes_test():
    splits = {
        "train": [_make_record(1, "dup_fp", "text a"), _make_record(2, "uniq_tr", "text b")],
        "validation": [_make_record(3, "uniq_va", "text c")],
        "test": [_make_record(4, "dup_fp", "text d")],
    }
    assert verify_no_leakage(splits)["audio_leakage_detected"] is True
    cleaned, removed = remove_cross_split_audio_duplicates(splits)
    assert removed == 1
    assert len(cleaned["test"]) == 1
    assert len(cleaned["train"]) == 1
    assert verify_no_leakage(cleaned)["audio_leakage_detected"] is False
