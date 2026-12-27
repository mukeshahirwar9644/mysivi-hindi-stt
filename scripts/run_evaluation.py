"""Run dataset quality audit, leakage verification, real Base Whisper Small
evaluation on the untouched FLEURS Hindi test split, and generate plots.

Never fabricates metrics: every number saved to results/ is actually measured.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import (
    inspect_and_clean_split,
    load_audio_for_record,
    remove_cross_split_audio_duplicates,
    save_manifest_json,
    verify_no_leakage,
)
from src.evaluate import (
    compute_asr_metrics,
    save_comparison_artifacts,
    transcribe_batch_whisper,
)
from src.train import configure_whisper_for_hindi


def plot_dataset_overview(split_stats: Dict[str, Any], durations_by_split: Dict[str, List[float]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=180)
    fig.patch.set_facecolor("white")

    colors = {"train": "#2563EB", "validation": "#D97706", "test": "#0F766E"}
    order = [s for s in ("train", "validation", "test") if s in durations_by_split]

    # Panel 1: Duration histograms
    for sp in order:
        axes[0].hist(
            durations_by_split[sp],
            bins=24,
            alpha=0.55,
            density=True,
            color=colors[sp],
            label=f"{sp.capitalize()} (n={len(durations_by_split[sp])})",
        )
    axes[0].set_title("FLEURS Hindi (hi_in) — Audio Duration Distribution", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Utterance Duration (seconds)")
    axes[0].set_ylabel("Density")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False)

    # Panel 2: Hours per split
    hours = [split_stats[s]["total_duration_hours"] for s in order]
    bars = axes[1].bar(
        [s.capitalize() for s in order],
        hours,
        color=[colors[s] for s in order],
        width=0.55,
        edgecolor="#1E293B",
        linewidth=0.6,
    )
    for bar, h, sp in zip(bars, hours, order):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.08,
            f"{h:.2f} hrs\n({split_stats[sp]['kept_rows']} clips)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[1].set_title("Total Validated Audio Duration per Split", fontsize=11.5, fontweight="bold")
    axes[1].set_ylabel("Total Audio (hours)")
    axes[1].set_ylim(0, max(hours) * 1.25 if hours else 1)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_error_breakdown(base_err: Dict[str, Any], ft_err: Dict[str, Any] | None, out_path: Path) -> None:
    cats = list(base_err["counts"].keys())
    pretty = [
        "Matra / Diacritic",
        "Nukta Variant",
        "Conjunct / Halant",
        "Numeral Mismatch",
        "Code-Mix (Latin)",
        "Other Substitution",
        "Deletion",
        "Insertion",
    ]
    b_vals = [base_err["counts"][c] for c in cats]

    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=180)
    fig.patch.set_facecolor("white")
    y = np.arange(len(cats))
    if ft_err is not None:
        f_vals = [ft_err["counts"][c] for c in cats]
        h = 0.36
        ax.barh(y + h / 2, b_vals, height=h, color="#2563EB", label="Base (openai/whisper-small)")
        ax.barh(y - h / 2, f_vals, height=h, color="#0F766E", label="Fine-Tuned")
        ax.legend(frameon=False)
    else:
        bars = ax.barh(y, b_vals, height=0.58, color="#2563EB", label="Base (openai/whisper-small)")
        for bar, v in zip(bars, b_vals):
            ax.text(bar.get_width() + max(b_vals) * 0.015, bar.get_y() + bar.get_height() / 2, str(v), va="center", fontsize=9, fontweight="bold")
        ax.set_xlim(0, max(b_vals) * 1.15 if b_vals else 10)
        ax.legend(frameon=False)

    ax.set_yticks(y)
    ax.set_yticklabels(pretty, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Word Error Count")
    ax.set_title("Hindi Word-Level Error Category Breakdown (Untouched Test Split)", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_baseline_wer_summary(base_metrics: Dict[str, Any], ft_metrics: Dict[str, Any] | None, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=180)
    fig.patch.set_facecolor("white")

    # Left: WER & CER bar chart
    labels = ["WER (%)", "CER (%)"]
    x = np.arange(len(labels))
    b_vals = [base_metrics["wer_percent"], base_metrics["cer_percent"]]
    if ft_metrics is not None:
        f_vals = [ft_metrics["wer_percent"], ft_metrics["cer_percent"]]
        w = 0.34
        bars_b = axes[0].bar(x - w / 2, b_vals, w, label="Base Model", color="#2563EB")
        bars_f = axes[0].bar(x + w / 2, f_vals, w, label="Fine-Tuned Model", color="#0F766E")
        for bar in list(bars_b) + list(bars_f):
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{bar.get_height():.2f}%", ha="center", fontsize=9, fontweight="bold")
        axes[0].legend(frameon=False)
        axes[0].set_title("Base vs Fine-Tuned WER & CER", fontsize=11.5, fontweight="bold")
    else:
        bars_b = axes[0].bar(x, b_vals, 0.48, label="Base (openai/whisper-small)", color=["#2563EB", "#0F766E"])
        for bar in bars_b:
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{bar.get_height():.2f}%", ha="center", fontsize=10, fontweight="bold")
        axes[0].set_title("Measured Baseline WER & CER (Untouched Test)", fontsize=11, fontweight="bold")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=10)
    axes[0].set_ylabel("Error Rate (%)")
    axes[0].set_ylim(0, max(b_vals + ([ft_metrics["wer_percent"]] if ft_metrics else [0])) * 1.25)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.35)

    # Right: S / D / I word alignment counts
    sdi_labels = ["Substitutions", "Deletions", "Insertions"]
    sx = np.arange(len(sdi_labels))
    b_sdi = [base_metrics["substitutions"], base_metrics["deletions"], base_metrics["insertions"]]
    bars_s = axes[1].bar(sx, b_sdi, 0.52, color=["#DC2626", "#D97706", "#7C3AED"])
    for bar, v in zip(bars_s, b_sdi):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(b_sdi) * 0.02, str(v), ha="center", fontsize=9.5, fontweight="bold")
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels(sdi_labels, fontsize=9.5)
    axes[1].set_ylabel("Count (words)")
    axes[1].set_ylim(0, max(b_sdi) * 1.22 if max(b_sdi) else 10)
    axes[1].set_title("Base Model Alignment Error Counts", fontsize=11, fontweight="bold")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "data_cache" / "fleurs_hi_in"))
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--base-model", default="openai/whisper-small")
    parser.add_argument("--finetuned-model", default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inspect available splits
    available_splits = [sp for sp in ("train", "validation", "test") if (data_dir / f"{sp}.parquet").exists()]
    print("Available splits:", available_splits)
    splits: Dict[str, Any] = {}
    split_stats: Dict[str, Any] = {}
    durations_by_split: Dict[str, List[float]] = {}
    for sp in available_splits:
        print(f"Inspecting {sp}.parquet ...")
        recs, st = inspect_and_clean_split(data_dir / f"{sp}.parquet", sp)
        splits[sp] = recs
        split_stats[sp] = st
        durations_by_split[sp] = [r.duration_sec for r in recs]
        print(f"  {sp}: kept={st['kept_rows']}/{st['raw_rows_inspected']}, hours={st['total_duration_hours']}, drops={st['drop_reasons']}")

    # 2. Cross-split dedup & leakage verification
    splits, cross_removed = remove_cross_split_audio_duplicates(splits)
    leakage = verify_no_leakage(splits)
    print(f"Cross-split audio duplicates removed: {cross_removed}")
    print("Leakage report:", json.dumps(leakage, indent=2))

    # Save dataset stats & manifest
    stats_payload = {
        "dataset": "google/fleurs (hi_in)",
        "license": "CC BY 4.0",
        "splits": split_stats,
        "cross_split_audio_duplicates_removed": cross_removed,
        "leakage_report": leakage,
    }
    (results_dir / "dataset_stats.json").write_text(json.dumps(stats_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    save_manifest_json(splits, results_dir / "split_manifest.json")
    plot_dataset_overview(split_stats, durations_by_split, results_dir / "dataset_distribution.png")

    # 3. Evaluate Base model on untouched test split
    test_records = splits["test"]
    if args.max_test_samples is not None:
        test_records = test_records[: args.max_test_samples]
    print(f"Loading audio for {len(test_records)} untouched test records ...")
    table_cache: Dict[str, Any] = {}
    test_audio = [load_audio_for_record(r, table_cache) for r in test_records]
    test_refs = [r.raw_transcription for r in test_records]
    test_ids = [r.record_id for r in test_records]
    test_durs = [r.duration_sec for r in test_records]
    total_audio_sec = float(sum(test_durs))

    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading base model '{args.base_model}' on {device} ...")
    processor = WhisperProcessor.from_pretrained(args.base_model, language="Hindi", task="transcribe")
    base_model = WhisperForConditionalGeneration.from_pretrained(args.base_model)
    base_model = configure_whisper_for_hindi(base_model, processor, language="Hindi", language_code="hi", task="transcribe", use_cache=True)

    print(f"Running REAL baseline inference on {len(test_records)} test clips ({total_audio_sec/60:.1f} min audio) ...")
    t_start = time.perf_counter()
    base_preds, base_time = transcribe_batch_whisper(
        base_model,
        processor,
        test_audio,
        batch_size=args.batch_size,
        num_beams=1,
        device=device,
    )
    print(f"Base inference finished in {base_time:.1f}s (wall {time.perf_counter()-t_start:.1f}s)")
    base_metrics = compute_asr_metrics(
        test_refs,
        base_preds,
        model_name=args.base_model,
        total_audio_duration_sec=total_audio_sec,
        inference_time_sec=base_time,
    )
    print("MEASURED BASE METRICS:", json.dumps(base_metrics.__dict__, indent=2))

    # 4. Optional fine-tuned evaluation (if checkpoint path exists)
    ft_preds = None
    ft_metrics = None
    if args.finetuned_model and Path(args.finetuned_model).exists():
        print(f"Loading fine-tuned model '{args.finetuned_model}' on {device} ...")
        ft_proc = WhisperProcessor.from_pretrained(args.finetuned_model)
        ft_model = WhisperForConditionalGeneration.from_pretrained(args.finetuned_model)
        ft_preds, ft_time = transcribe_batch_whisper(
            ft_model,
            ft_proc,
            test_audio,
            batch_size=args.batch_size,
            num_beams=1,
            device=device,
        )
        ft_metrics = compute_asr_metrics(
            test_refs,
            ft_preds,
            model_name=str(args.finetuned_model),
            total_audio_duration_sec=total_audio_sec,
            inference_time_sec=ft_time,
        )
        print("MEASURED FINE-TUNED METRICS:", json.dumps(ft_metrics.__dict__, indent=2))

    # 5. Save artifacts & plots
    meta = {
        "evaluation_device": device,
        "torch_version": torch.__version__,
        "dataset": "google/fleurs (hi_in) official test split",
        "evaluated_test_samples": len(test_records),
        "total_test_samples_available": len(splits["test"]),
        "total_audio_duration_sec": round(total_audio_sec, 2),
        "decoding": "greedy (num_beams=1)",
        "language": "hi",
        "task": "transcribe",
        "finetuned_status": "evaluated" if ft_metrics is not None else "pending_gpu_colab_training (no local CUDA GPU available)",
    }
    artifacts = save_comparison_artifacts(
        test_refs,
        base_preds,
        ft_preds,
        base_metrics,
        ft_metrics,
        results_dir=results_dir,
        record_ids=test_ids,
        durations=test_durs,
        metadata=meta,
    )
    saved_metrics = json.loads(Path(artifacts["metrics_json"]).read_text(encoding="utf-8"))
    plot_error_breakdown(
        saved_metrics["base_error_analysis"],
        saved_metrics.get("finetuned_error_analysis"),
        results_dir / "error_breakdown.png",
    )
    plot_baseline_wer_summary(
        saved_metrics["base_model"],
        saved_metrics.get("finetuned_model"),
        results_dir / "wer_cer_summary.png",
    )
    print("Saved evaluation artifacts:", artifacts)


if __name__ == "__main__":
    main()
