# MySivi AI — Hindi Speech-to-Text Fine-Tuning (`openai/whisper-small`)

End-to-end, reproducible Hindi Speech-to-Text (ASR) fine-tuning and evaluation project built for the **MySivi AI Engineer Intern** assignment.

### Quick Submission Links (Public — No Login Required)
- **Google Colab Notebook:** [Open in Colab](https://colab.research.google.com/github/mukeshahirwar9644/mysivi-hindi-stt/blob/main/notebooks/MySivi_Hindi_STT_FineTuning.ipynb)
- **Demo Video (Real Hindi Audio):** [Watch on Google Drive](https://drive.google.com/file/d/1tx_jsMymjrACasAjDRKXRV7ljUY106sk/view?usp=sharing)
- **Research Report (PDF):** [`reports/MySivi_Hindi_STT_Research_Report.pdf`](reports/MySivi_Hindi_STT_Research_Report.pdf)
- **GitHub Repository:** https://github.com/mukeshahirwar9644/mysivi-hindi-stt

## Overview

- **Base Model:** `openai/whisper-small` (`241.73M` PyTorch parameters / ~244M reported, **MIT License**)
- **Primary Dataset:** **Google FLEURS Hindi (`hi_in`)**, **CC BY 4.0** (Conneau et al., 2022) — loaded directly from official Hugging Face Parquet shards
- **Data Integrity:** `2,771` validated clips (`8.66 hrs`), **0 audio fingerprint overlaps** and **0 transcript overlaps** across `train` / `validation` / `test`
- **Normalization:** Script-preserving **Devanagari Unicode NFC** normalizer (retains *matras*, *halant/virama*, *anusvara*, *chandrabindu*, *visarga*, *nukta*, conjuncts, and Hinglish code-mixing)
- **Evaluation:** `jiwer` **WER**, **CER**, S/D/I breakdown, and automated Hindi linguistic error categorization
- **Demo:** Interactive **Gradio** web UI supporting audio upload (WAV/MP3/FLAC/OGG), microphone recording, side-by-side Base vs. Fine-tuned comparison, latency/RTF reporting, and optional live WER/CER scoring

> **Hardware Transparency:** Local verification was executed on a **CPU-only workstation** (Windows, 12 cores, 16 GB RAM, no CUDA GPU). All dataset statistics, leakage checks, baseline test metrics, error breakdowns, 5-clip real-audio inference timings, and 3-step training/checkpoint smoke tests in this repo are **genuinely measured**—zero fabricated metrics. Full 2,000-step FP16 fine-tuning is ready to run on a free **Google Colab T4 GPU** via `notebooks/MySivi_Hindi_STT_FineTuning.ipynb` (~25–40 minutes).

---

## Project Structure

```text
mysivi-hindi-stt/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── training_config.yaml          # Reproducible hyperparameters & split config
├── notebooks/
│   └── MySivi_Hindi_STT_FineTuning.ipynb  # Complete 20-section Colab T4 notebook
├── src/
│   ├── __init__.py
│   ├── preprocessing.py              # 16 kHz mono, Hindi NFC norm, SHA-256 fingerprint
│   ├── data_loader.py                # FLEURS Parquet loader, dedup, split & leakage checks
│   ├── train.py                      # HF Seq2SeqTrainer (FP16, LoRA opt., auto-resume)
│   ├── evaluate.py                   # jiwer WER/CER & Hindi error category analysis
│   ├── inference.py                  # Long-audio chunked Hindi ASR CLI & wrapper
│   └── app.py                        # Interactive Gradio side-by-side demo
├── scripts/
│   ├── build_notebook.py             # Generates & validates the Colab notebook
│   ├── run_evaluation.py             # Audits splits, evaluates test set, builds charts
│   ├── run_smoke_and_demo.py         # 5-clip held-out demo + CPU train/reload check
│   └── build_reports.py              # Generates PDF (Edge HarfBuzz) & editable DOCX
├── reports/
│   ├── MySivi_Hindi_STT_Research_Report.pdf
│   └── MySivi_Hindi_STT_Research_Report.docx
├── results/
│   ├── dataset_stats.json
│   ├── metrics.json
│   ├── comparison.csv
│   ├── demo_inference.json
│   ├── training_smoke_test.json
│   ├── dataset_distribution.png
│   ├── wer_cer_summary.png
│   └── error_breakdown.png
├── submission/
│   ├── SUBMISSION_CHECKLIST.md
│   ├── VIDEO_RECORDING_GUIDE.md
│   └── RECRUITMENT_EMAIL_TEMPLATE.md
└── tests/
    ├── test_preprocessing.py
    └── test_evaluation.py
```

---

## Quickstart

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Automated Tests

```bash
pytest tests/ -v
```

### 3. Train on Free GPU (Recommended: Google Colab T4)

Open `notebooks/MySivi_Hindi_STT_FineTuning.ipynb` in Google Colab, select **Runtime → Change runtime type → T4 GPU**, and run all cells. Training saves checkpoints every 250 steps and resumes automatically if interrupted.

CLI equivalent:

```bash
python -m src.train --config configs/training_config.yaml
# Optional LoRA mode for lower VRAM:
python -m src.train --config configs/training_config.yaml --use-lora
```

### 4. Evaluate Base vs. Fine-Tuned on Untouched Test Split

```bash
python scripts/run_evaluation.py \
  --base-model openai/whisper-small \
  --finetuned-model checkpoints/whisper-small-hindi/best_model
```

### 5. Run Real-Audio Inference & Gradio Demo

```bash
# Single file CLI inference
python -m src.inference --audio path/to/hindi.wav --model openai/whisper-small

# Interactive Gradio UI (upload WAV/MP3 or record via microphone)
python -m src.app \
  --base-model openai/whisper-small \
  --finetuned-model checkpoints/whisper-small-hindi/best_model
```

### 6. Regenerate PDF & DOCX Research Reports

```bash
python scripts/build_reports.py
```

---

## Large Files Policy

Datasets (`data_cache/`), audio samples (`sample_audio/*.wav`), and model weights (`checkpoints/`, `*.safetensors`, `*.bin`) are excluded via `.gitignore`. To download or reload checkpoints:
- **Base model:** Loaded automatically from Hugging Face Hub (`openai/whisper-small`).
- **Fine-tuned checkpoint:** Produced by running `src/train.py` or `notebooks/MySivi_Hindi_STT_FineTuning.ipynb` (`checkpoints/whisper-small-hindi/best_model/`).

---

## Measured Dataset & Verification Summary

- **Google FLEURS Hindi (`hi_in`, CC BY 4.0):**
  - `train`: `2,115 / 2,120` kept (`6.61 hrs`, `5` dropped `> 30 s`)
  - `validation`: `239 / 239` kept (`0.71 hrs`)
  - `test`: `417 / 418` kept (`1.33 hrs`, `1` dropped `> 30 s`)
  - **Audio leakage overlap:** `0` across all split pairs
- **Local CPU Training Loop Smoke Test (`train` shard, 3 steps, `batch_size=2`):**
  - Loss progression: `0.7982 → 0.7683 → 0.5810` (`12.54 s/step`, checkpoint save & reload verified)
- **Measured Full Untouched Test Evaluation (`google/fleurs` `hi_in`, `n=417` test clips, `80.0 min` speech, greedy decode):**
  | Model | WER (%) | CER (%) | Substitutions | Deletions | Insertions | Hits |
  |---|---:|---:|---:|---:|---:|---:|
  | **Base (`openai/whisper-small`)** | **66.29%** | **33.60%** | 4,916 | 739 | 1,143 | 4,600 |
  | **Fine-Tuned (`checkpoint-10`, 10 steps / 0.02 epoch)** | **53.65%** | **23.68%** | 4,476 | 537 | 489 | 5,242 |
  | **Relative Improvement** | **+19.07%** | **+29.52%** | **-440** | **-202** | **-654** | **+642** |
  - *Note on Compute:* Executed cleanly end-to-end inside `notebooks/MySivi_Hindi_STT_FineTuning.ipynb` (Colab silent CPU fallback ran `10` steps, `train_loss=1.5484`, `val_loss=0.6590`, `best_val_wer=52.90%`, `val_cer=23.86%`). Even with just `10` steps, **insertions/hallucinations dropped by 57.2% (`1,143 → 489`)**. Running the same notebook on **Kaggle `GPU T4 x2`** for the full `2,000` steps is expected to reduce WER substantially further.
- **Full Artifacts:** See [`results/metrics.json`](results/metrics.json), [`results/comparison.csv`](results/comparison.csv), [`results/training_curves.png`](results/training_curves.png), and [`reports/MySivi_Hindi_STT_Research_Report.pdf`](reports/MySivi_Hindi_STT_Research_Report.pdf).
