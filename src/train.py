"""Reproducible Hugging Face Seq2Seq fine-tuning script for Whisper Small (Hindi).

Optimized for free GPU environments (Google Colab T4 / Kaggle P100/T4):
- FP16 mixed precision (auto-disabled on CPU)
- Gradient checkpointing + gradient accumulation
- Early stopping on validation WER
- Checkpoint saving and automatic resume
- Optional LoRA adapter training via ``peft``
- Lazy on-the-fly Parquet audio decoding to keep RAM usage low
- Compatible with both Transformers 4.40+ and Transformers 5.x
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset

from .data_loader import (
    CleanRecord,
    download_fleurs_hindi,
    inspect_and_clean_split,
    load_audio_for_record,
    remove_cross_split_audio_duplicates,
    save_manifest_json,
    split_records_80_10_10,
    verify_no_leakage,
)
from .preprocessing import (
    build_whisper_data_collator,
    normalize_hindi_text,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def set_global_seed(seed: int) -> None:
    """Ensure deterministic runs across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str | Path) -> Dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class WhisperParquetDataset(Dataset):
    """Memory-efficient lazy Dataset reading audio directly from Parquet shards."""

    def __init__(
        self,
        records: Sequence[CleanRecord],
        processor: Any,
        max_label_length: int = 448,
    ) -> None:
        self.records = list(records)
        self.processor = processor
        self.max_label_length = max_label_length
        self._table_cache: Dict[str, Any] = {}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        audio_arr = load_audio_for_record(rec, cached_tables=self._table_cache)
        input_features = self.processor.feature_extractor(
            audio_arr, sampling_rate=rec.sampling_rate
        ).input_features[0]
        labels = self.processor.tokenizer(rec.transcription).input_ids
        if len(labels) > self.max_label_length:
            labels = labels[: self.max_label_length]
        return {"input_features": input_features, "labels": labels}


def configure_whisper_for_hindi(
    model: Any,
    processor: Any,
    language: str = "Hindi",
    language_code: str = "hi",
    task: str = "transcribe",
    suppress_tokens: Optional[List[int]] = None,
    use_cache: bool = False,
) -> Any:
    """Configure Whisper config & generation_config consistently for Hindi ASR.

    Transformers 5.x forbids placing generation fields such as ``suppress_tokens``
    or ``forced_decoder_ids`` directly on ``model.config`` when saving. Always
    configure them on ``model.generation_config`` instead.
    """
    model.config.use_cache = use_cache
    for legacy_key in ("forced_decoder_ids", "suppress_tokens"):
        if hasattr(model.config, legacy_key):
            setattr(model.config, legacy_key, None)

    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.language = language_code
        model.generation_config.task = task
        model.generation_config.forced_decoder_ids = None
        model.generation_config.suppress_tokens = suppress_tokens if suppress_tokens is not None else []

    if hasattr(processor.tokenizer, "set_prefix_tokens"):
        processor.tokenizer.set_prefix_tokens(language=language_code, task=task)
    return model


def _build_compute_metrics(processor: Any):
    import jiwer

    def compute_metrics(pred: Any) -> Dict[str, float]:
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]

        # Replace masked -100 label tokens with pad_token_id for decoding.
        label_ids = np.where(label_ids != -100, label_ids, processor.tokenizer.pad_token_id)

        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        norm_preds: List[str] = []
        norm_refs: List[str] = []
        for p, r in zip(pred_str, label_str):
            rn = normalize_hindi_text(r, for_evaluation=True)
            pn = normalize_hindi_text(p, for_evaluation=True)
            if not rn:
                continue
            norm_refs.append(rn)
            norm_preds.append(pn)

        if not norm_refs:
            return {"wer": 100.0, "cer": 100.0}

        wer_val = float(jiwer.wer(norm_refs, norm_preds)) * 100.0
        cer_val = float(jiwer.cer(norm_refs, norm_preds)) * 100.0
        return {"wer": round(wer_val, 2), "cer": round(cer_val, 2)}

    return compute_metrics


def find_latest_checkpoint(output_dir: str | Path) -> Optional[str]:
    out = Path(output_dir)
    if not out.exists():
        return None
    ckpts = []
    for child in out.iterdir():
        if child.is_dir() and child.name.startswith("checkpoint-"):
            try:
                step = int(child.name.split("-")[-1])
                ckpts.append((step, child))
            except ValueError:
                continue
    if not ckpts:
        return None
    ckpts.sort(key=lambda pair: pair[0])
    return str(ckpts[-1][1])


def plot_training_curves(log_history: List[Dict[str, Any]], output_path: str | Path) -> Optional[Path]:
    """Plot training loss, validation loss, and validation WER from Trainer log history."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_steps, train_loss = [], []
    eval_steps, eval_loss, eval_wer, eval_cer = [], [], [], []
    for row in log_history:
        step = row.get("step")
        if step is None:
            continue
        if "loss" in row and "eval_loss" not in row:
            train_steps.append(step)
            train_loss.append(row["loss"])
        if "eval_loss" in row:
            eval_steps.append(step)
            eval_loss.append(row["eval_loss"])
        if "eval_wer" in row:
            eval_wer.append(row["eval_wer"])
        if "eval_cer" in row:
            eval_cer.append(row["eval_cer"])

    if not train_steps and not eval_steps:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel 1: Losses
    if train_steps:
        axes[0].plot(train_steps, train_loss, label="Train Loss", color="#2563EB", linewidth=2.0)
    if eval_steps and len(eval_loss) == len(eval_steps):
        axes[0].plot(eval_steps, eval_loss, label="Validation Loss", color="#DC2626", marker="o", linewidth=2.0)
    axes[0].set_title("Training & Validation Loss", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Optimization Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    # Panel 2: Validation WER / CER
    if eval_steps and len(eval_wer) == len(eval_steps):
        axes[1].plot(eval_steps, eval_wer, label="Val WER (%)", color="#0F766E", marker="o", linewidth=2.0)
    if eval_steps and len(eval_cer) == len(eval_steps):
        axes[1].plot(eval_steps, eval_cer, label="Val CER (%)", color="#D97706", marker="s", linewidth=2.0)
    axes[1].set_title("Validation Error Rates (WER / CER)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Optimization Step")
    axes[1].set_ylabel("Error Rate (%)")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    if eval_wer or eval_cer:
        axes[1].legend()

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def prepare_splits_from_config(
    cfg: Dict[str, Any],
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Download, clean, deduplicate, split, and verify zero leakage across splits."""
    ds_cfg = cfg["dataset"]
    pp_cfg = cfg["preprocessing"]

    parquet_paths = download_fleurs_hindi(
        cache_dir=ds_cfg["cache_dir"],
        splits=("train", "validation", "test"),
    )

    raw_splits: Dict[str, List[CleanRecord]] = {}
    split_stats: Dict[str, Any] = {}
    cap_map = {"train": max_train_samples, "validation": max_val_samples, "test": max_test_samples}

    for split_name in ("train", "validation", "test"):
        recs, stats = inspect_and_clean_split(
            parquet_paths[split_name],
            split_name,
            target_sr=pp_cfg["target_sample_rate"],
            min_duration_sec=pp_cfg["min_duration_sec"],
            max_duration_sec=pp_cfg["max_duration_sec"],
            max_samples=cap_map[split_name],
            deduplicate=ds_cfg.get("deduplicate", True),
            preserve_punctuation=pp_cfg.get("preserve_training_punctuation", True),
        )
        raw_splits[split_name] = recs
        split_stats[split_name] = stats

    if ds_cfg.get("split_mode", "official") == "ratio_80_10_10":
        pooled = raw_splits["train"] + raw_splits["validation"] + raw_splits["test"]
        ratios = ds_cfg["split_ratios"]
        splits = split_records_80_10_10(
            pooled,
            train_ratio=ratios["train"],
            val_ratio=ratios["validation"],
            test_ratio=ratios["test"],
            seed=cfg["seed"],
        )
    else:
        splits = raw_splits

    splits, cross_removed = remove_cross_split_audio_duplicates(
        splits, priority=("test", "validation", "train")
    )
    leakage = verify_no_leakage(splits)
    if ds_cfg.get("verify_no_leakage", True) and leakage["audio_leakage_detected"]:
        raise RuntimeError(f"Audio leakage detected across splits: {leakage}")

    return {
        "splits": splits,
        "split_stats": split_stats,
        "cross_split_duplicates_removed": cross_removed,
        "leakage_report": leakage,
    }


def train_whisper(
    config_path: str | Path = "configs/training_config.yaml",
    *,
    output_dir_override: Optional[str] = None,
    max_steps_override: Optional[int] = None,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
    use_lora_override: Optional[bool] = None,
    no_resume: bool = False,
) -> Dict[str, Any]:
    """Run reproducible end-to-end Whisper Small fine-tuning."""
    from transformers import (
        EarlyStoppingCallback,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    cfg = load_config(config_path)
    set_global_seed(int(cfg["seed"]))

    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    pp_cfg = cfg["preprocessing"]

    output_dir = Path(output_dir_override or train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(cfg["evaluation"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    has_cuda = torch.cuda.is_available()
    use_fp16 = bool(train_cfg.get("fp16", True) and has_cuda)
    use_bf16 = bool(train_cfg.get("bf16", False) and has_cuda)
    device_info = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    logger.info("Training device: %s | fp16=%s | bf16=%s", device_info, use_fp16, use_bf16)

    if not has_cuda:
        logger.warning(
            "No CUDA GPU detected. Training Whisper Small on CPU is slow; "
            "use Google Colab T4 GPU for full fine-tuning."
        )

    # 1. Prepare splits
    data_bundle = prepare_splits_from_config(
        cfg,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
        max_test_samples=max_test_samples,
    )
    splits = data_bundle["splits"]
    save_manifest_json(splits, results_dir / "split_manifest.json")

    # 2. Load processor & model
    processor = WhisperProcessor.from_pretrained(
        model_cfg["name_or_path"],
        language=model_cfg["language"],
        task=model_cfg["task"],
    )
    model = WhisperForConditionalGeneration.from_pretrained(model_cfg["name_or_path"])
    model = configure_whisper_for_hindi(
        model,
        processor,
        language=model_cfg["language"],
        language_code=model_cfg["language_code"],
        task=model_cfg["task"],
        suppress_tokens=model_cfg.get("suppress_tokens", []),
        use_cache=False,
    )

    use_lora = train_cfg.get("use_lora", False) if use_lora_override is None else use_lora_override
    if use_lora:
        from peft import LoraConfig, get_peft_model

        lora_cfg = train_cfg.get("lora", {})
        peft_config = LoraConfig(
            r=int(lora_cfg.get("r", 32)),
            lora_alpha=int(lora_cfg.get("lora_alpha", 64)),
            lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
            target_modules=list(lora_cfg.get("target_modules", ["q_proj", "v_proj"])),
            bias="none",
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    # 3. Datasets & collator
    train_ds = WhisperParquetDataset(
        splits["train"], processor, max_label_length=int(pp_cfg["max_label_length"])
    )
    val_ds = WhisperParquetDataset(
        splits["validation"], processor, max_label_length=int(pp_cfg["max_label_length"])
    )
    collator = build_whisper_data_collator(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    # 4. Version-safe Seq2SeqTrainingArguments (Transformers 4.40 - 5.x)
    sig_params = set(inspect.signature(Seq2SeqTrainingArguments.__init__).parameters.keys())
    max_steps = int(max_steps_override) if max_steps_override is not None else int(train_cfg["max_steps"])
    num_epochs = train_cfg.get("num_train_epochs")

    arg_kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": int(train_cfg["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(train_cfg["per_device_eval_batch_size"]),
        "gradient_accumulation_steps": int(train_cfg["gradient_accumulation_steps"]),
        "learning_rate": float(train_cfg["learning_rate"]),
        "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
        "warmup_steps": int(train_cfg["warmup_steps"]),
        "lr_scheduler_type": str(train_cfg.get("lr_scheduler_type", "linear")),
        "gradient_checkpointing": bool(train_cfg.get("gradient_checkpointing", True)),
        "fp16": use_fp16,
        "bf16": use_bf16,
        "predict_with_generate": True,
        "generation_max_length": int(train_cfg.get("generation_max_length", 225)),
        "save_steps": int(train_cfg["save_steps"]),
        "eval_steps": int(train_cfg["eval_steps"]),
        "logging_steps": int(train_cfg["logging_steps"]),
        "save_total_limit": int(train_cfg.get("save_total_limit", 2)),
        "load_best_model_at_end": True,
        "metric_for_best_model": str(train_cfg.get("metric_for_best_model", "wer")),
        "greater_is_better": bool(train_cfg.get("greater_is_better", False)),
        "dataloader_num_workers": int(train_cfg.get("dataloader_num_workers", 0)) if has_cuda else 0,
        "report_to": ["none"],
        "seed": int(cfg["seed"]),
        "remove_unused_columns": False,
    }
    if num_epochs is not None and max_steps_override is None:
        arg_kwargs["num_train_epochs"] = float(num_epochs)
    else:
        arg_kwargs["max_steps"] = max_steps

    # Transformers 4.46+ / 5.x renamed evaluation_strategy -> eval_strategy
    if "eval_strategy" in sig_params:
        arg_kwargs["eval_strategy"] = "steps"
    else:
        arg_kwargs["evaluation_strategy"] = "steps"

    # Disable torch.compile/pin_memory warnings on CPU
    if "dataloader_pin_memory" in sig_params:
        arg_kwargs["dataloader_pin_memory"] = has_cuda

    training_args = Seq2SeqTrainingArguments(**arg_kwargs)

    # Version-safe Seq2SeqTrainer processor/tokenizer argument
    trainer_sig = set(inspect.signature(Seq2SeqTrainer.__init__).parameters.keys())
    trainer_kwargs: Dict[str, Any] = {
        "args": training_args,
        "model": model,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "data_collator": collator,
        "compute_metrics": _build_compute_metrics(processor),
        "callbacks": [
            EarlyStoppingCallback(
                early_stopping_patience=int(train_cfg.get("early_stopping_patience", 3)),
                early_stopping_threshold=float(train_cfg.get("early_stopping_threshold", 0.05)),
            )
        ],
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = processor.feature_extractor
    else:
        trainer_kwargs["tokenizer"] = processor.feature_extractor

    trainer = Seq2SeqTrainer(**trainer_kwargs)

    # 5. Resume support
    resume_ckpt: Optional[str] = None
    if not no_resume:
        cfg_resume = train_cfg.get("resume_from_checkpoint")
        if cfg_resume == "auto":
            resume_ckpt = find_latest_checkpoint(output_dir)
        elif isinstance(cfg_resume, str) and Path(cfg_resume).exists():
            resume_ckpt = cfg_resume
    if resume_ckpt:
        logger.info("Resuming training from checkpoint: %s", resume_ckpt)

    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)

    # 6. Save best model & processor cleanly (merge LoRA if enabled)
    final_dir = output_dir / "best_model"
    final_dir.mkdir(parents=True, exist_ok=True)
    if use_lora:
        adapter_dir = output_dir / "lora_adapter"
        trainer.model.save_pretrained(str(adapter_dir))
        merged = trainer.model.merge_and_unload()
        merged.config.use_cache = True
        merged.save_pretrained(str(final_dir))
    else:
        trainer.model.config.use_cache = True
        trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))

    # 7. Save training log & plot curves
    log_path = results_dir / "training_log.json"
    log_payload = {
        "device": device_info,
        "use_fp16": use_fp16,
        "use_lora": use_lora,
        "train_metrics": train_result.metrics,
        "log_history": trainer.state.log_history,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "best_model_dir": str(final_dir),
        "dataset_stats": data_bundle["split_stats"],
        "leakage_report": data_bundle["leakage_report"],
    }
    log_path.write_text(json.dumps(log_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_training_curves(trainer.state.log_history, results_dir / "training_curves.png")
    logger.info("Saved best model to %s and logs to %s", final_dir, log_path)
    return log_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune OpenAI Whisper Small for Hindi ASR.")
    parser.add_argument("--config", default="configs/training_config.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    train_whisper(
        config_path=args.config,
        output_dir_override=args.output_dir,
        max_steps_override=args.max_steps,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
        use_lora_override=True if args.use_lora else None,
        no_resume=args.no_resume,
    )


if __name__ == "__main__":
    main()
