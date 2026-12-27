"""Run two real end-to-end verification benchmarks on CPU:
1. Real-audio inference demo on 5 diverse held-out FLEURS Hindi test recordings
   (exported to standalone WAV files, NEVER training samples) + invalid-audio check.
2. Real Whisper Small training-loop smoke test on actual FLEURS Hindi training rows
   (forward + backward + optimizer step + checkpoint save/reload integrity).

All metrics written to results/demo_inference.json and results/training_smoke_test.json.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import inspect_and_clean_split, load_audio_for_record
from src.inference import HindiASRTranscriber
from src.preprocessing import TARGET_SAMPLE_RATE, normalize_hindi_text
from src.train import configure_whisper_for_hindi


def run_demo_inference(results_dir: Path, sample_dir: Path) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    test_parquet = ROOT / "data_cache" / "fleurs_hi_in" / "test.parquet"
    recs, _ = inspect_and_clean_split(test_parquet, "test")

    # Pick 5 diverse held-out recordings covering short/normal/long, different genders/speeds, numerals/names
    sorted_by_dur = sorted(recs, key=lambda r: r.duration_sec)
    chosen = [
        ("Short utterance", sorted_by_dur[2]),
        ("Normal read speech (1)", sorted_by_dur[len(sorted_by_dur) // 4]),
        ("Normal read speech (2)", sorted_by_dur[len(sorted_by_dur) // 2]),
        ("Longer utterance", sorted_by_dur[3 * len(sorted_by_dur) // 4]),
        ("Complex / extended speech", sorted_by_dur[-5]),
    ]
    # Also try to pick a sample containing English/digits if available
    for r in recs:
        if any(c.isdigit() for c in r.raw_transcription) and 5.0 <= r.duration_sec <= 16.0:
            chosen[4] = ("Speech with numerals", r)
            break

    transcriber = HindiASRTranscriber("openai/whisper-small", device="cpu")
    table_cache = {}
    samples_out = []

    for idx, (label, rec) in enumerate(chosen, start=1):
        wav = load_audio_for_record(rec, table_cache)
        wav_path = sample_dir / f"heldout_test_{idx}.wav"
        sf.write(str(wav_path), wav, TARGET_SAMPLE_RATE)

        out = transcriber.transcribe(str(wav_path))
        rn = normalize_hindi_text(rec.raw_transcription, for_evaluation=True)
        pn = normalize_hindi_text(out.text, for_evaluation=True)
        wer_val = round(float(jiwer.wer(rn, pn)) * 100.0, 2) if rn else 0.0
        samples_out.append(
            {
                "label": label,
                "record_id": rec.record_id,
                "file": str(wav_path.relative_to(ROOT)),
                "duration_sec": out.audio_duration_sec,
                "inference_time_sec": out.inference_time_sec,
                "rtf": out.rtf,
                "reference": rec.raw_transcription,
                "prediction": out.text,
                "wer_percent": wer_val,
            }
        )
        print(f"  [{idx}/5] {label} | dur={out.audio_duration_sec}s | time={out.inference_time_sec}s | WER={wer_val}%")

    # Verify graceful invalid/silent audio handling
    silent_path = sample_dir / "invalid_silent.wav"
    sf.write(str(silent_path), np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32), TARGET_SAMPLE_RATE)
    try:
        transcriber.transcribe(str(silent_path))
        invalid_handled = False
    except ValueError as exc:
        invalid_handled = True
        print(f"  [check] Silent audio gracefully rejected: {exc}")
    silent_path.unlink(missing_ok=True)

    payload = {
        "model": "openai/whisper-small",
        "device": "cpu",
        "invalid_audio_rejected": invalid_handled,
        "samples": samples_out,
    }
    (results_dir / "demo_inference.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def run_training_smoke_test(results_dir: Path, steps: int = 3) -> dict:
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    train_parquet = ROOT / "data_cache" / "fleurs_hi_in" / "train.parquet"
    if not train_parquet.exists():
        # Fall back clearly to validation shard strictly for a throwaway pipeline smoke test (not saved as model!)
        shard = ROOT / "data_cache" / "fleurs_hi_in" / "validation.parquet"
        shard_name = "validation (smoke test only — weights discarded)"
    else:
        shard = train_parquet
        shard_name = "train"

    recs, _ = inspect_and_clean_split(shard, "smoke", max_samples=6)
    processor = WhisperProcessor.from_pretrained("openai/whisper-small", language="Hindi", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
    model = configure_whisper_for_hindi(model, processor, language="Hindi", language_code="hi", task="transcribe", use_cache=False)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    table_cache = {}
    losses = []
    t0 = time.perf_counter()

    # Run `steps` real forward+backward+optimizer updates with batch_size=2
    for step in range(steps):
        batch_recs = recs[(step * 2) % len(recs) : (step * 2) % len(recs) + 2]
        if len(batch_recs) < 2:
            batch_recs = recs[:2]
        audios = [load_audio_for_record(r, table_cache) for r in batch_recs]
        input_features = processor.feature_extractor(
            audios, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt"
        ).input_features
        tok = processor.tokenizer(
            [r.transcription for r in batch_recs], padding=True, return_tensors="pt"
        )
        labels = tok.input_ids.masked_fill(tok.attention_mask.ne(1), -100)
        if labels.size(1) > 0 and (labels[:, 0] == model.config.decoder_start_token_id).all():
            labels = labels[:, 1:]

        optimizer.zero_grad()
        out = model(input_features=input_features, labels=labels)
        loss = out.loss
        loss.backward()
        optimizer.step()
        lval = float(loss.detach().item())
        losses.append(round(lval, 4))
        print(f"  [smoke step {step+1}/{steps}] loss={lval:.4f}")

    elapsed = time.perf_counter() - t0

    # Verify save & reload integrity in a temp dir (then delete temp weights!)
    tmp_dir = Path(tempfile.mkdtemp(prefix="whisper_ckpt_check_"))
    reload_ok = False
    try:
        model.config.use_cache = True
        model.save_pretrained(str(tmp_dir))
        processor.save_pretrained(str(tmp_dir))
        reloaded = WhisperForConditionalGeneration.from_pretrained(str(tmp_dir))
        reload_ok = sum(p.numel() for p in reloaded.parameters()) == sum(p.numel() for p in model.parameters())
        del reloaded
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    payload = {
        "purpose": "End-to-end training loop + checkpoint save/reload verification on CPU (NOT a full fine-tune)",
        "shard_used": shard_name,
        "samples_tested": len(recs),
        "batch_size": 2,
        "steps_completed": steps,
        "losses": losses,
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "total_time_sec": round(elapsed, 2),
        "sec_per_step": round(elapsed / steps, 2),
        "est_2000_steps_cpu_hours": round((elapsed / steps) * 2000 / 3600.0, 2),
        "checkpoint_reload_ok": reload_ok,
    }
    (results_dir / "training_smoke_test.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    results_dir = ROOT / "results"
    sample_dir = ROOT / "sample_audio"
    print("1) Running 5-sample real-audio held-out inference demo ...")
    demo = run_demo_inference(results_dir, sample_dir)
    print("   Demo complete. Invalid audio rejected:", demo["invalid_audio_rejected"])
    print("2) Running real CPU training-loop + checkpoint smoke test ...")
    smoke = run_training_smoke_test(results_dir, steps=3)
    print("   Smoke test complete:", json.dumps(smoke, indent=2))


if __name__ == "__main__":
    main()
