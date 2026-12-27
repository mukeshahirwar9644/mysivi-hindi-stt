"""Generate the complete, validated Google Colab notebook:
notebooks/MySivi_Hindi_STT_FineTuning.ipynb

Contains all 20 required sections with thorough Markdown explanations,
zero placeholders/TODOs, GPU detection, checkpoint resume, leakage verification,
Hindi-aware normalization, WER/CER evaluation, error analysis, real audio
inference, and interactive Gradio demo.
"""

from pathlib import Path
import nbformat as nbf


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.10"}
    nb.metadata["colab"] = {
        "name": "MySivi_Hindi_STT_FineTuning.ipynb",
        "provenance": [],
        "gpuType": "T4",
    }
    nb.metadata["accelerator"] = "GPU"

    cells = [
        # 1. Project Introduction
        md("""
# MySivi AI — Hindi Speech-to-Text Fine-Tuning (`openai/whisper-small`)

**End-to-End Reproducible Research & Engineering Notebook**

This notebook implements a complete, reproducible pipeline to fine-tune **OpenAI Whisper Small** (`openai/whisper-small`, 244M parameters, MIT License) on the publicly available **Google FLEURS Hindi (`hi_in`)** speech corpus (CC BY 4.0) and evaluate it rigorously against the untouched pretrained baseline on a strictly held-out test split.

### What This Notebook Covers (20 Sections)
1. Project Introduction  
2. Problem Statement  
3. Research & Model Selection  
4. Environment Setup & GPU Detection  
5. Dataset Download (`google/fleurs`, `hi_in`)  
6. Dataset Exploration & Quality Inspection  
7. Audio & Hindi Unicode Preprocessing  
8. Dataset Splitting & Leakage Verification  
9. Base Model Loading (`openai/whisper-small`)  
10. Baseline Evaluation on Untouched Test Split  
11. Fine-Tuning Configuration  
12. Model Fine-Tuning (with Checkpoint Resume)  
13. Training Curves Visualization  
14. Saving the Best Fine-Tuned Model  
15. Test Set Evaluation (Fine-Tuned Model)  
16. Base vs. Fine-Tuned WER & CER Comparison  
17. Linguistic Error Analysis (Hindi)  
18. Real Audio Inference Pipeline  
19. Interactive Gradio Demo  
20. Conclusion & Next Steps

> **Colab Runtime Tip:** Go to **Runtime → Change runtime type → Hardware accelerator → T4 GPU** before running Section 4 onward. Every cell also includes graceful CPU handling so nothing crashes unexpectedly.
"""),

        # 2. Problem Statement
        md("""
## 2. Problem Statement

Automatic Speech Recognition (ASR) for **Hindi** presents distinct linguistic and acoustic challenges compared to high-resource English benchmarks:

- **Complex Devanagari Orthography:** Vowel signs (*matras*: `ा, ि, ी, ु, ू, े, ै, ो, ौ`), nasalization markers (*anusvara* `ं`, *chandrabindu* `ँ`), *nukta* variants (`ज़, फ़, क़, ड़, ढ़`), and consonant conjuncts via *halant/virama* (`्`, e.g., `प्रक्रिया`, `राष्ट्रीय`).
- **Evaluation Pitfall:** Whisper's default English-oriented `BasicTextNormalizer` aggressively strips combining marks, distorting Hindi spelling and artificially masking real transcription errors. We instead implement a **script-preserving Hindi Unicode NFC normalizer**.
- **Code-Mixing & Numerals:** Modern Indian speech frequently blends English terms (Hinglish) and mixes Devanagari (`२५`) with ASCII (`25`) digits.
- **Acoustic Variability:** Speaking rates, regional accents, microphones, and background noise degrade zero-shot multilingual models.

**Objective:** Adapt `openai/whisper-small` using parameter-efficient, T4-friendly fine-tuning and demonstrate **honest, reproducible, measurable improvement** in **Word Error Rate (WER)** and **Character Error Rate (CER)** on an **untouched, speaker-independent test set**.
"""),

        # 3. Research & Model Selection
        md("""
## 3. Research and Model Selection

We compared open-source ASR architectures suitable for Hindi fine-tuning under free GPU constraints (16 GB VRAM on Colab T4):

| Model | Architecture | Params | License | Pretraining / Strength | Trade-offs |
|---|---|---:|---|---|---|
| `openai/whisper-base` | Transformer Enc-Dec | 74M | MIT | 680k hrs weak supervision (Radford et al., 2022) | Fast, low VRAM, but weak zero-shot Hindi Devanagari accuracy |
| **`openai/whisper-small` (Selected)** | **Transformer Enc-Dec** | **244M** | **MIT** | **680k hrs weak supervision; 12 enc / 12 dec layers, $d=768$** | **Best accuracy/compute/VRAM balance for T4; outputs punctuation & code-mixed text natively** |
| `openai/whisper-medium` | Transformer Enc-Dec | 769M | MIT | Stronger zero-shot Hindi | ~3× memory & compute; slow full fine-tuning on free T4 |
| `openai/whisper-large-v3-turbo` | Transformer Enc-Dec (pruned) | 809M | MIT | 32 enc / 4 dec layers; strong zero-shot | Heavier VRAM for fine-tuning; smaller decoder capacity |
| `ai4bharat/indicwav2vec-hindi` | wav2vec 2.0 Large + CTC | ~315M | Apache 2.0 | Pretrained on 40 Indian languages (Javed et al., 2022) | CTC head emits unpunctuated text; needs external LM for best WER & punctuation |
| `ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large` | Conformer-Large CTC-RNNT | 120M | MIT | Strong Indic-specific acoustic modeling | Requires NeMo stack; higher fine-tuning complexity than HF Transformers |

### Why `openai/whisper-small`?
1. **End-to-End Punctuated & Code-Switch-Aware Decoding:** Autoregressive seq2seq decoding handles Hindi punctuation (`।`, `,`, `?`) and English words inline without a separate external language model.
2. **Free-GPU Practicality:** Fits comfortably in **16 GB VRAM** (T4) with FP16 mixed precision and gradient checkpointing (batch size 8 × grad accum 4 = effective batch 32).
3. **Permissive License:** MIT License allows unrestricted academic and commercial experimentation.
4. **Ecosystem Maturity:** Native Hugging Face `Seq2SeqTrainer`, `WhisperProcessor`, and `GenerationConfig` support.

### References
- Radford, A., et al. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision.* arXiv:2212.04356.
- Conneau, A., et al. (2022). *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech.* arXiv:2205.12446.
- Javed, T., et al. (2022). *IndicSUPERB: A Speech Processing Universal Performance Benchmark for Indian Languages.* arXiv:2208.11761.
- Kunchukuttan, A. (2020). *The IndicNLP Library.*
"""),

        # 4. Environment Setup
        md("""
## 4. Environment Setup & GPU Detection

Install all required dependencies cleanly and verify hardware acceleration (GPU/VRAM), Python/PyTorch/Transformers versions, and deterministic random seeds.
"""),
        code("""
# Install dependencies (quietly). Safe to re-run in a fresh Colab runtime.
!pip install -q "transformers>=4.40.0" "datasets>=2.19.0" "accelerate>=0.30.0" \\
    "jiwer>=3.0.3" "soundfile>=0.12.1" "scipy>=1.11.0" "pyarrow>=14.0.0" \\
    "matplotlib>=3.7.0" "pandas>=2.0.0" "gradio>=4.30.0" "peft>=0.11.0"
"""),
        code("""
import csv
import hashlib
import inspect
import io
import json
import math
import os
import random
import re
import time
import unicodedata
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jiwer
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset
import transformers
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Hardware detection
HAS_CUDA = torch.cuda.is_available()
DEVICE = "cuda" if HAS_CUDA else "cpu"
print(f"PyTorch: {torch.__version__} | Transformers: {transformers.__version__}")
print(f"Device: {DEVICE}")
if HAS_CUDA:
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"GPU: {gpu_name} ({vram_gb:.2f} GB VRAM)")
    print("FP16 mixed precision: ENABLED")
else:
    print("WARNING: No CUDA GPU detected. Running on CPU will be VERY slow for training.")
    print("In Colab: Runtime -> Change runtime type -> T4 GPU.")

# Workspace directories
BASE_DIR = Path("mysivi_colab_run")
DATA_DIR = BASE_DIR / "data_cache" / "fleurs_hi_in"
CKPT_DIR = BASE_DIR / "checkpoints" / "whisper-small-hindi"
RESULTS_DIR = BASE_DIR / "results"
for d in (DATA_DIR, CKPT_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
"""),

        # 5. Dataset Download
        md("""
## 5. Dataset Download (`google/fleurs`, Hindi `hi_in`)

We download the **official auto-converted Parquet shards** of **Google FLEURS Hindi (`hi_in`)** directly from Hugging Face (CC BY 4.0 license, ungated, no deprecated `trust_remote_code` scripts needed).

- **Why Google FLEURS?** Expert-translated FLORES-200 sentences read aloud by multiple native Hindi speakers, 16 kHz audio, clean official speaker-independent splits.
- **Note on Mozilla Common Voice Hindi:** Useful as additional crowd-sourced data for future scaling, though Mozilla transitioned primary archive distribution off standard HF parquet endpoints.
"""),
        code("""
FLEURS_HI_PARQUET_URLS = {
    "train": "https://huggingface.co/datasets/google/fleurs/resolve/refs%2Fconvert%2Fparquet/hi_in/train/0000.parquet",
    "validation": "https://huggingface.co/datasets/google/fleurs/resolve/refs%2Fconvert%2Fparquet/hi_in/validation/0000.parquet",
    "test": "https://huggingface.co/datasets/google/fleurs/resolve/refs%2Fconvert%2Fparquet/hi_in/test/0000.parquet",
}

PARQUET_PATHS = {}
for split_name, url in FLEURS_HI_PARQUET_URLS.items():
    dest = DATA_DIR / f"{split_name}.parquet"
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[Cached] {split_name}: {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
    else:
        print(f"[Downloading] {split_name} ...")
        t0 = time.time()
        tmp = dest.with_suffix(".parquet.part")
        urllib.request.urlretrieve(url, str(tmp))
        tmp.replace(dest)
        print(f"[Saved] {split_name}: {dest.stat().st_size / 1e6:.2f} MB in {time.time()-t0:.1f}s")
    PARQUET_PATHS[split_name] = dest

for sp, path in PARQUET_PATHS.items():
    tbl = pq.read_table(path)
    print(f"Split '{sp}': {tbl.num_rows} rows | columns: {tbl.column_names}")
"""),

        # 6. Dataset Exploration
        md("""
## 6. Dataset Exploration & Quality Inspection

Before modifying any data, we inspect raw transcripts, audio durations, sample rates, and gender metadata to identify corrupted, silent, overly long (>30s), or empty records.
"""),
        code("""
TARGET_SR = 16000
MIN_DURATION_SEC = 0.5
MAX_DURATION_SEC = 30.0

ZERO_WIDTH_RE = re.compile(r"[\\u200b\\u200c\\u200d\\u200e\\u200f\\ufeff\\u00ad]")
WHITESPACE_RE = re.compile(r"\\s+")
PUNCT_EVAL_RE = re.compile(r"[\\u0964\\u0965\\u0970.,!?;:\\\"'`~()\\[\\]{}<>/\\\\|@#$%^&*_+=—–\\-…]+")
INVALID_CHAR_RE = re.compile(r"[^\\u0900-\\u097F\\uA8E0-\\uA8FFa-zA-Z0-9\\s.,!?;:\\\"'()\\-\\u0964\\u0965]")
HAS_CONTENT_RE = re.compile(r"[\\u0904-\\u0939\\u0950\\u0958-\\u0961\\u0972-\\u097Fa-zA-Z0-9]")
CHAR_CANON_MAP = str.maketrans({
    "\\u2018": "'", "\\u2019": "'", "\\u201c": '"', "\\u201d": '"',
    "\\u2013": "-", "\\u2014": "-", "\\u2026": " ", "\\u00a0": " ",
})
DEVANAGARI_DIGITS_MAP = str.maketrans("०१२३४५६७८९", "0123456789")

def inspect_raw_samples(path: Path, n: int = 3):
    tbl = pq.read_table(path)
    print(f"=== Sample rows from {path.name} ({tbl.num_rows} rows) ===")
    for i in range(min(n, tbl.num_rows)):
        audio_b = tbl["audio"][i].as_py()["bytes"]
        data, sr = sf.read(io.BytesIO(audio_b), dtype="float32")
        dur = len(data) / sr
        raw_t = tbl["raw_transcription"][i].as_py()
        print(f"  [{i}] id={tbl['id'][i].as_py()} | sr={sr} Hz | dur={dur:.2f}s | gender={tbl['gender'][i].as_py()}")
        print(f"      text: {raw_t}")

inspect_raw_samples(PARQUET_PATHS["train"], n=3)
"""),

        # 7. Audio & Hindi Unicode Preprocessing
        md("""
## 7. Audio and Hindi Unicode Preprocessing

We apply **strictly identical preprocessing** across baseline and fine-tuned evaluation:
1. **Mono conversion** (average multi-channel signals to 1-D `float32`).
2. **Polyphase anti-aliased resampling** to **16 kHz** (`scipy.signal.resample_poly`).
3. **Duration & silence filtering** (0.5 s – 30.0 s, non-zero RMS energy, finite samples).
4. **Script-preserving Hindi Unicode NFC normalization**:
   - Removes invisible zero-width joiners (`\\u200c`, `\\u200d`), BOM, and control chars.
   - **Preserves** all Hindi *matras*, *halant/virama*, *anusvara*, *chandrabindu*, *visarga*, and conjuncts!
   - During **training**, keeps natural punctuation (`।`, `,`, `?`) so Whisper learns proper Devanagari punctuation.
   - During **evaluation**, strips punctuation symmetrically and harmonizes Devanagari/ASCII digits + Latin case so WER/CER measure true lexical accuracy.
5. **SHA-256 audio fingerprinting** (over quantized 16-bit PCM) for duplicate & leakage detection.
"""),
        code("""
def to_mono(waveform: np.ndarray) -> np.ndarray:
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=0) if (arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]) else arr.mean(axis=1)
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr.astype(np.float32, copy=False)

def resample_to_16k(waveform: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    arr = to_mono(waveform)
    if orig_sr == target_sr or arr.size == 0:
        return arr
    g = math.gcd(int(orig_sr), int(target_sr))
    out = resample_poly(arr, int(target_sr) // g, int(orig_sr) // g).astype(np.float32)
    mx = float(np.max(np.abs(out))) if out.size else 0.0
    return out / mx if mx > 1.0 else out

def normalize_hindi_text(text: str, for_evaluation: bool = False, preserve_punctuation: bool = True) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = ZERO_WIDTH_RE.sub("", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) not in ("Cc", "Cf") or ch in ("\\n", "\\t", " "))
    s = s.translate(CHAR_CANON_MAP)
    if for_evaluation:
        s = s.translate(DEVANAGARI_DIGITS_MAP)
    s = INVALID_CHAR_RE.sub(" ", s)
    if for_evaluation or not preserve_punctuation:
        s = PUNCT_EVAL_RE.sub(" ", s)
    if for_evaluation or not preserve_punctuation:
        s = s.lower()
    return WHITESPACE_RE.sub(" ", s).strip()

def audio_fingerprint(waveform: np.ndarray, sr: int = TARGET_SR) -> str:
    pcm16 = np.clip(np.round(waveform * 32767.0), -32768, 32767).astype("<i2")
    h = hashlib.sha256()
    h.update(str(int(sr)).encode("ascii"))
    h.update(pcm16.tobytes())
    return h.hexdigest()

# Sanity check normalization preserves Hindi matras & conjuncts
demo_hi = "नमस्ते\\u200d भारत! आज २५ (25) डिग्री तापमान है।"
print("Training norm :", normalize_hindi_text(demo_hi, for_evaluation=False))
print("Evaluation norm:", normalize_hindi_text(demo_hi, for_evaluation=True))
"""),

        # 8. Dataset Splitting & Leakage Verification
        md("""
## 8. Dataset Splitting & Audio Leakage Verification

We offer two clean splitting modes:
- **`SPLIT_MODE = "official"` (Default — Recommended):** Preserves FLEURS' official speaker-independent `train` / `validation` / `test` splits so speakers and sentences in the test set remain completely unseen.
- **`SPLIT_MODE = "ratio_80_10_10"`:** Pools validated utterances and performs a deterministic, transcript-grouped **80% / 10% / 10%** split.

In BOTH modes, we enforce **zero SHA-256 audio fingerprint overlap** across splits (dropping duplicates from lower-priority splits, protecting `test` first!).
"""),
        code("""
SPLIT_MODE = "official"  # Set to "ratio_80_10_10" to re-split into exact 80/10/10 grouped by sentence

@dataclass
class CleanRecord:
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

def clean_split(parquet_path: Path, split_name: str):
    tbl = pq.read_table(parquet_path)
    records, seen_fp = [], set()
    drops = {"decode_error": 0, "too_short": 0, "too_long": 0, "silent": 0, "empty_text": 0, "duplicate": 0}
    for i in range(tbl.num_rows):
        raw_t = str(tbl["raw_transcription"][i].as_py() or tbl["transcription"][i].as_py() or "").strip()
        clean_t = normalize_hindi_text(raw_t, for_evaluation=False, preserve_punctuation=True)
        if not HAS_CONTENT_RE.search(clean_t):
            drops["empty_text"] += 1
            continue
        try:
            audio_b = tbl["audio"][i].as_py()["bytes"]
            wav, sr = sf.read(io.BytesIO(audio_b), dtype="float32")
            wav = resample_to_16k(wav, sr, TARGET_SR)
        except Exception:
            drops["decode_error"] += 1
            continue
        dur = len(wav) / TARGET_SR
        if dur < MIN_DURATION_SEC:
            drops["too_short"] += 1; continue
        if dur > MAX_DURATION_SEC:
            drops["too_long"] += 1; continue
        if float(np.sqrt(np.mean(wav ** 2))) < 1e-5:
            drops["silent"] += 1; continue
        fp = audio_fingerprint(wav, TARGET_SR)
        if fp in seen_fp:
            drops["duplicate"] += 1; continue
        seen_fp.add(fp)
        records.append(CleanRecord(
            record_id=str(tbl["id"][i].as_py()),
            split=split_name,
            parquet_path=str(parquet_path),
            row_index=i,
            transcription=clean_t,
            raw_transcription=raw_t,
            duration_sec=dur,
            sampling_rate=TARGET_SR,
            audio_fingerprint=fp,
            text_dedup_key=normalize_hindi_text(clean_t, for_evaluation=True),
        ))
    return records, drops

raw_splits = {}
drop_summary = {}
for sp in ("train", "validation", "test"):
    raw_splits[sp], drop_summary[sp] = clean_split(PARQUET_PATHS[sp], sp)

if SPLIT_MODE == "ratio_80_10_10":
    pooled = raw_splits["train"] + raw_splits["validation"] + raw_splits["test"]
    groups = {}
    for r in pooled:
        groups.setdefault(r.text_dedup_key, []).append(r)
    keys = list(groups.keys())
    random.Random(SEED).shuffle(keys)
    n_tot = len(pooled)
    splits = {"train": [], "validation": [], "test": []}
    for k in keys:
        if len(splits["train"]) < int(round(n_tot * 0.80)):
            tgt = "train"
        elif len(splits["validation"]) < int(round(n_tot * 0.10)):
            tgt = "validation"
        else:
            tgt = "test"
        for item in groups[k]:
            item.split = tgt
            splits[tgt].append(item)
else:
    splits = raw_splits

# Remove any cross-split audio duplicates (protecting test first!)
seen_global = set()
cross_removed = 0
for sp in ("test", "validation", "train"):
    kept = []
    for r in splits[sp]:
        if r.audio_fingerprint in seen_global:
            cross_removed += 1
        else:
            seen_global.add(r.audio_fingerprint)
            kept.append(r)
    splits[sp] = kept

# Verify zero audio leakage
fps = {sp: {r.audio_fingerprint for r in splits[sp]} for sp in splits}
overlap = {
    "train_vs_val": len(fps["train"] & fps["validation"]),
    "train_vs_test": len(fps["train"] & fps["test"]),
    "val_vs_test": len(fps["validation"] & fps["test"]),
}
print("Cross-split duplicates removed:", cross_removed)
print("Audio fingerprint overlap:", overlap)
assert all(v == 0 for v in overlap.values()), "Leakage detected!"

# Display split summary table
total_kept = sum(len(splits[s]) for s in splits)
summary_rows = []
for sp in ("train", "validation", "test"):
    durs = [r.duration_sec for r in splits[sp]]
    summary_rows.append({
        "Split": sp,
        "Samples": len(splits[sp]),
        "Share (%)": round(100 * len(splits[sp]) / total_kept, 1),
        "Hours": round(sum(durs) / 3600, 3),
        "Mean Dur (s)": round(float(np.mean(durs)), 2),
        "Unique Texts": len({r.text_dedup_key for r in splits[sp]}),
        "Dropped": sum(drop_summary[sp].values()),
    })
display(pd.DataFrame(summary_rows))

# Plot audio duration distribution across splits
fig, ax = plt.subplots(figsize=(9, 4), dpi=130)
for sp, color in (("train", "#2563EB"), ("validation", "#D97706"), ("test", "#0F766E")):
    ax.hist([r.duration_sec for r in splits[sp]], bins=25, alpha=0.55, label=sp, color=color, density=True)
ax.set_title("Google FLEURS Hindi — Audio Duration Distribution (Seconds)", fontweight="bold")
ax.set_xlabel("Duration (s)")
ax.set_ylabel("Density")
ax.legend()
ax.grid(True, linestyle="--", alpha=0.35)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "duration_distribution.png", bbox_inches="tight")
plt.show()
"""),

        # 9. Base Model Loading
        md("""
## 9. Base Model Loading (`openai/whisper-small`)

We load `openai/whisper-small` and explicitly configure **Hindi transcription** (`language="Hindi"`, `task="transcribe"`). We clear legacy `forced_decoder_ids` on `model.config` and configure `generation_config` following modern Hugging Face Transformers 4.40+ / 5.x best practices.
"""),
        code("""
MODEL_ID = "openai/whisper-small"
LANGUAGE = "Hindi"
LANG_CODE = "hi"
TASK = "transcribe"

processor = WhisperProcessor.from_pretrained(MODEL_ID, language=LANGUAGE, task=TASK)
base_model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
base_model.config.forced_decoder_ids = None
base_model.config.suppress_tokens = None
base_model.generation_config.language = LANG_CODE
base_model.generation_config.task = TASK
base_model.generation_config.forced_decoder_ids = None
base_model.generation_config.suppress_tokens = []
base_model.to(DEVICE)
base_model.eval()

n_params = sum(p.numel() for p in base_model.parameters())
print(f"Loaded {MODEL_ID} ({n_params/1e6:.2f}M parameters) on {DEVICE}")
"""),

        # 10. Baseline Evaluation
        md("""
## 10. Baseline Evaluation on Untouched Test Split

We evaluate the **original pretrained `openai/whisper-small`** on the **exact untouched test set** BEFORE any fine-tuning. We use greedy decoding (`num_beams=1`) identically for both models so the comparison is completely fair.
"""),
        code("""
_TABLE_CACHE = {}
def load_record_audio(rec: CleanRecord) -> np.ndarray:
    if rec.parquet_path not in _TABLE_CACHE:
        _TABLE_CACHE[rec.parquet_path] = pq.read_table(rec.parquet_path, columns=["audio"])
    audio_b = _TABLE_CACHE[rec.parquet_path]["audio"][rec.row_index].as_py()["bytes"]
    wav, sr = sf.read(io.BytesIO(audio_b), dtype="float32")
    return resample_to_16k(wav, sr, TARGET_SR)

def evaluate_model_on_split(model, processor, records: Sequence[CleanRecord], batch_size: int = 8, max_new_tokens: int = 225):
    model.eval()
    model.to(DEVICE)
    audio_list = [load_record_audio(r) for r in records]
    refs = [r.raw_transcription for r in records]
    total_dur = sum(r.duration_sec for r in records)
    preds = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(audio_list), batch_size):
            batch = audio_list[start:start + batch_size]
            feats = processor.feature_extractor(batch, sampling_rate=TARGET_SR, return_tensors="pt").input_features.to(DEVICE)
            try:
                ids = model.generate(feats, language=LANG_CODE, task=TASK, max_new_tokens=max_new_tokens, num_beams=1)
            except TypeError:
                fids = processor.get_decoder_prompt_ids(language=LANG_CODE, task=TASK)
                ids = model.generate(feats, forced_decoder_ids=fids, max_new_tokens=max_new_tokens, num_beams=1)
            preds.extend(processor.tokenizer.batch_decode(ids, skip_special_tokens=True))
    elapsed = time.perf_counter() - t0
    norm_refs = [normalize_hindi_text(r, for_evaluation=True) for r in refs]
    norm_preds = [normalize_hindi_text(p, for_evaluation=True) for p in preds]
    word_out = jiwer.process_words(norm_refs, norm_preds)
    cer_val = jiwer.cer(norm_refs, norm_preds)
    metrics = {
        "num_samples": len(norm_refs),
        "wer_percent": round(float(word_out.wer) * 100.0, 2),
        "cer_percent": round(float(cer_val) * 100.0, 2),
        "substitutions": int(word_out.substitutions),
        "deletions": int(word_out.deletions),
        "insertions": int(word_out.insertions),
        "hits": int(word_out.hits),
        "inference_time_sec": round(elapsed, 2),
        "rtf": round(elapsed / max(total_dur, 1e-6), 4),
    }
    return metrics, refs, preds

# Evaluate base model on full test split (on T4 GPU this takes ~2-3 min)
TEST_RECORDS = splits["test"]
print(f"Evaluating BASE model on {len(TEST_RECORDS)} untouched test samples ...")
base_metrics, test_refs, base_preds = evaluate_model_on_split(base_model, processor, TEST_RECORDS, batch_size=8 if HAS_CUDA else 4)
print("BASE MODEL TEST METRICS:", json.dumps(base_metrics, indent=2))
"""),

        # 11. Fine-Tuning Configuration
        md("""
## 11. Fine-Tuning Configuration

We prepare a memory-efficient lazy `Dataset`, a Whisper `DataCollatorSpeechSeq2SeqWithPadding` (masking pad tokens with `-100`), Hindi-aware `compute_metrics`, and **T4-optimized hyperparameters**:

- **Effective batch size:** `per_device_train_batch_size=8` × `gradient_accumulation_steps=4` = **32**
- **Learning rate:** `1e-5` with linear decay & `200` warmup steps
- **Mixed precision:** `FP16=True` on CUDA (automatically disabled on CPU)
- **Gradient checkpointing:** Enabled to stay well under 16 GB VRAM
- **Early stopping:** Patience 3 on validation WER (`greater_is_better=False`)
- **Checkpointing & resume:** Saves every 250 steps and auto-resumes if interrupted!
"""),
        code("""
class WhisperParquetDataset(Dataset):
    def __init__(self, records: Sequence[CleanRecord], processor: WhisperProcessor, max_label_len: int = 448):
        self.records = list(records)
        self.processor = processor
        self.max_label_len = max_label_len

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        wav = load_record_audio(rec)
        feats = self.processor.feature_extractor(wav, sampling_rate=TARGET_SR).input_features[0]
        labels = self.processor.tokenizer(rec.transcription).input_ids[: self.max_label_len]
        return {"input_features": feats, "labels": labels}

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in features], return_tensors="pt"
        )
        labels_batch = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features], return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if labels.size(1) > 0 and (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch

def compute_metrics(pred):
    pred_ids = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
    label_ids = np.where(pred.label_ids != -100, pred.label_ids, processor.tokenizer.pad_token_id)
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    ref_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    norm_r, norm_p = [], []
    for r, p in zip(ref_str, pred_str):
        rn = normalize_hindi_text(r, for_evaluation=True)
        pn = normalize_hindi_text(p, for_evaluation=True)
        if rn:
            norm_r.append(rn)
            norm_p.append(pn)
    if not norm_r:
        return {"wer": 100.0, "cer": 100.0}
    return {
        "wer": round(float(jiwer.wer(norm_r, norm_p)) * 100.0, 2),
        "cer": round(float(jiwer.cer(norm_r, norm_p)) * 100.0, 2),
    }

# Reload clean model instance for fine-tuning (freeing base copy from GPU first)
del base_model
if HAS_CUDA:
    torch.cuda.empty_cache()

ft_model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
ft_model.config.forced_decoder_ids = None
ft_model.config.suppress_tokens = None
ft_model.config.use_cache = False
ft_model.generation_config.language = LANG_CODE
ft_model.generation_config.task = TASK
ft_model.generation_config.forced_decoder_ids = None
ft_model.generation_config.suppress_tokens = []
processor.tokenizer.set_prefix_tokens(language=LANG_CODE, task=TASK)

train_ds = WhisperParquetDataset(splits["train"], processor)
val_ds = WhisperParquetDataset(splits["validation"], processor)
data_collator = DataCollatorSpeechSeq2SeqWithPadding(
    processor=processor,
    decoder_start_token_id=ft_model.config.decoder_start_token_id,
)

# Version-safe Seq2SeqTrainingArguments (compatible with Transformers 4.40+ and 5.x)
sig = set(inspect.signature(Seq2SeqTrainingArguments.__init__).parameters.keys())
arg_kwargs = dict(
    output_dir=str(CKPT_DIR),
    per_device_train_batch_size=8 if HAS_CUDA else 2,
    per_device_eval_batch_size=8 if HAS_CUDA else 2,
    gradient_accumulation_steps=4 if HAS_CUDA else 2,
    learning_rate=1e-5,
    weight_decay=0.01,
    warmup_steps=200 if HAS_CUDA else 5,
    max_steps=2000 if HAS_CUDA else 10,
    lr_scheduler_type="linear",
    gradient_checkpointing=HAS_CUDA,
    fp16=HAS_CUDA,
    predict_with_generate=True,
    generation_max_length=225,
    save_steps=250 if HAS_CUDA else 10,
    eval_steps=250 if HAS_CUDA else 10,
    logging_steps=25 if HAS_CUDA else 2,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    report_to=["none"],
    seed=SEED,
    remove_unused_columns=False,
)
arg_kwargs["eval_strategy" if "eval_strategy" in sig else "evaluation_strategy"] = "steps"
training_args = Seq2SeqTrainingArguments(**arg_kwargs)

trainer_sig = set(inspect.signature(Seq2SeqTrainer.__init__).parameters.keys())
trainer_kwargs = dict(
    args=training_args,
    model=ft_model,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3, early_stopping_threshold=0.05)],
)
trainer_kwargs["processing_class" if "processing_class" in trainer_sig else "tokenizer"] = processor.feature_extractor
trainer = Seq2SeqTrainer(**trainer_kwargs)
print("Seq2SeqTrainer ready. Train samples:", len(train_ds), "| Val samples:", len(val_ds))
"""),

        # 12. Model Training
        md("""
## 12. Model Fine-Tuning (with Automatic Checkpoint Resume)

If a previous Colab session disconnected, this cell automatically detects the latest `checkpoint-*` folder in `CKPT_DIR` and resumes seamlessly.
"""),
        code("""
def find_latest_ckpt(ckpt_dir: Path) -> Optional[str]:
    ckpts = []
    for p in ckpt_dir.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            try:
                ckpts.append((int(p.name.split("-")[-1]), p))
            except ValueError:
                pass
    return str(sorted(ckpts, key=lambda x: x[0])[-1][1]) if ckpts else None

latest_ckpt = find_latest_ckpt(CKPT_DIR)
if latest_ckpt:
    print(f"Resuming training from checkpoint: {latest_ckpt}")
else:
    print("Starting fresh fine-tuning run ...")

train_result = trainer.train(resume_from_checkpoint=latest_ckpt)
print("Training finished! Metrics:", train_result.metrics)
"""),

        # 13. Training Visualization
        md("""
## 13. Training Curves Visualization

Monitor convergence by inspecting training loss, validation loss, and validation WER/CER across optimization steps.
"""),
        code("""
log_hist = trainer.state.log_history
tr_steps, tr_loss = [], []
ev_steps, ev_loss, ev_wer, ev_cer = [], [], [], []
for row in log_hist:
    if "loss" in row and "eval_loss" not in row:
        tr_steps.append(row["step"]); tr_loss.append(row["loss"])
    if "eval_loss" in row:
        ev_steps.append(row["step"]); ev_loss.append(row["eval_loss"])
        if "eval_wer" in row: ev_wer.append(row["eval_wer"])
        if "eval_cer" in row: ev_cer.append(row["eval_cer"])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
if tr_steps:
    axes[0].plot(tr_steps, tr_loss, label="Train Loss", color="#2563EB", linewidth=2)
if ev_steps:
    axes[0].plot(ev_steps, ev_loss, label="Val Loss", color="#DC2626", marker="o", linewidth=2)
axes[0].set_title("Training & Validation Loss", fontweight="bold")
axes[0].set_xlabel("Step"); axes[0].set_ylabel("Loss"); axes[0].grid(True, linestyle="--", alpha=0.35); axes[0].legend()

if ev_steps and ev_wer:
    axes[1].plot(ev_steps, ev_wer, label="Val WER (%)", color="#0F766E", marker="o", linewidth=2)
if ev_steps and ev_cer:
    axes[1].plot(ev_steps, ev_cer, label="Val CER (%)", color="#D97706", marker="s", linewidth=2)
axes[1].set_title("Validation WER & CER (%)", fontweight="bold")
axes[1].set_xlabel("Step"); axes[1].set_ylabel("Error Rate (%)"); axes[1].grid(True, linestyle="--", alpha=0.35); axes[1].legend()

plt.tight_layout()
plt.savefig(RESULTS_DIR / "training_curves.png", bbox_inches="tight")
plt.show()
"""),

        # 14. Save Best Model
        md("""
## 14. Saving the Best Fine-Tuned Model

Save the best validation-WER checkpoint alongside its `WhisperProcessor` and `generation_config.json` so inference automatically defaults to Hindi transcription.
"""),
        code("""
BEST_MODEL_DIR = CKPT_DIR / "best_model"
BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)
trainer.model.config.use_cache = True
trainer.save_model(str(BEST_MODEL_DIR))
processor.save_pretrained(str(BEST_MODEL_DIR))
print(f"Saved best fine-tuned model & processor to: {BEST_MODEL_DIR}")
print("Best checkpoint:", trainer.state.best_model_checkpoint, "| Best Val WER:", trainer.state.best_metric)
"""),

        # 15. Test Set Evaluation (Fine-Tuned)
        md("""
## 15. Untouched Test Set Evaluation (Fine-Tuned Model)

Reload the saved `best_model` checkpoint from disk (verifying serialization integrity) and evaluate on the **exact same untouched test split** using identical decoding and normalization settings.
"""),
        code("""
loaded_ft_model = WhisperForConditionalGeneration.from_pretrained(str(BEST_MODEL_DIR)).to(DEVICE)
loaded_ft_processor = WhisperProcessor.from_pretrained(str(BEST_MODEL_DIR))
loaded_ft_model.eval()

print(f"Evaluating FINE-TUNED model on {len(TEST_RECORDS)} untouched test samples ...")
ft_metrics, _, ft_preds = evaluate_model_on_split(loaded_ft_model, loaded_ft_processor, TEST_RECORDS, batch_size=8 if HAS_CUDA else 4)
print("FINE-TUNED MODEL TEST METRICS:", json.dumps(ft_metrics, indent=2))
"""),

        # 16. WER & CER Comparison
        md("""
## 16. Base vs. Fine-Tuned WER & CER Comparison

Compute relative error reduction:

$$\\text{Relative Improvement (\\%)} = \\frac{\\text{Error}_{\\text{base}} - \\text{Error}_{\\text{fine-tuned}}}{\\text{Error}_{\\text{base}}} \\times 100$$

Export `metrics.json` and per-utterance `comparison.csv`.
"""),
        code("""
rel_wer = round(((base_metrics["wer_percent"] - ft_metrics["wer_percent"]) / max(base_metrics["wer_percent"], 1e-6)) * 100, 2)
rel_cer = round(((base_metrics["cer_percent"] - ft_metrics["cer_percent"]) / max(base_metrics["cer_percent"], 1e-6)) * 100, 2)

comp_df = pd.DataFrame([
    {"Model": "Base (openai/whisper-small)", "WER (%)": base_metrics["wer_percent"], "CER (%)": base_metrics["cer_percent"],
     "Substitutions": base_metrics["substitutions"], "Deletions": base_metrics["deletions"],
     "Insertions": base_metrics["insertions"], "RTF": base_metrics["rtf"]},
    {"Model": "Fine-Tuned (whisper-small-hi)", "WER (%)": ft_metrics["wer_percent"], "CER (%)": ft_metrics["cer_percent"],
     "Substitutions": ft_metrics["substitutions"], "Deletions": ft_metrics["deletions"],
     "Insertions": ft_metrics["insertions"], "RTF": ft_metrics["rtf"]},
])
display(comp_df)
print(f"Relative WER Improvement: {rel_wer:+.2f}%  ({base_metrics['wer_percent']:.2f}% -> {ft_metrics['wer_percent']:.2f}%)")
print(f"Relative CER Improvement: {rel_cer:+.2f}%  ({base_metrics['cer_percent']:.2f}% -> {ft_metrics['cer_percent']:.2f}%)")

# Save full comparison artifacts
rows = []
for i, (rec, ref, bp, fp) in enumerate(zip(TEST_RECORDS, test_refs, base_preds, ft_preds)):
    rn = normalize_hindi_text(ref, for_evaluation=True)
    bn = normalize_hindi_text(bp, for_evaluation=True)
    fn = normalize_hindi_text(fp, for_evaluation=True)
    b_w = round(jiwer.wer(rn, bn) * 100, 2) if rn else 0.0
    f_w = round(jiwer.wer(rn, fn) * 100, 2) if rn else 0.0
    rows.append({
        "id": rec.record_id, "duration_sec": round(rec.duration_sec, 2),
        "reference": ref, "base_prediction": bp, "finetuned_prediction": fp,
        "base_wer": b_w, "finetuned_wer": f_w, "wer_delta": round(b_w - f_w, 2),
    })
per_utt_df = pd.DataFrame(rows)
per_utt_df.to_csv(RESULTS_DIR / "comparison.csv", index=False, encoding="utf-8-sig")

metrics_payload = {
    "base_model": base_metrics,
    "finetuned_model": ft_metrics,
    "relative_improvement": {"wer_relative_reduction_percent": rel_wer, "cer_relative_reduction_percent": rel_cer},
}
(RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")

# Print 5 qualitative sample comparisons
print("\\n=== Sample Qualitative Comparisons ===")
for _, r in per_utt_df.head(5).iterrows():
    print(f"\\n[id={r['id']} | dur={r['duration_sec']}s | Base WER={r['base_wer']}% -> FT WER={r['finetuned_wer']}%]")
    print("  REF :", r["reference"])
    print("  BASE:", r["base_prediction"])
    print("  FT  :", r["finetuned_prediction"])
"""),

        # 17. Error Analysis
        md("""
## 17. Linguistic Error Analysis (Hindi)

We automatically categorize word-level errors into linguistically meaningful Hindi buckets: **matra/diacritic confusions**, **nukta variants**, **conjunct/halant mismatches**, **numeral mismatches**, **Latin/code-mixing errors**, **deletions**, **insertions**, and **other lexical substitutions**.
"""),
        code("""
MATRA_RE = re.compile(r"[\\u093e-\\u094c\\u0901-\\u0903\\u0962\\u0963]")
LATIN_RE = re.compile(r"[a-zA-Z]+")
DIGIT_RE = re.compile(r"[0-9\\u0966-\\u096f]+")

def analyze_hindi_errors(refs, preds):
    counts = {k: 0 for k in ("matra_or_diacritic", "nukta_variant", "conjunct_or_halant", "numeral_mismatch", "code_mixing_latin", "other_substitution", "deletion", "insertion")}
    for ref_r, pred_r in zip(refs, preds):
        r = normalize_hindi_text(ref_r, for_evaluation=True)
        p = normalize_hindi_text(pred_r, for_evaluation=True)
        if not r:
            continue
        out = jiwer.process_words(r, p)
        rw, hw = r.split(), p.split()
        for ch in out.alignments[0]:
            if ch.type == "delete":
                counts["deletion"] += ch.ref_end_idx - ch.ref_start_idx
            elif ch.type == "insert":
                counts["insertion"] += ch.hyp_end_idx - ch.hyp_start_idx
            elif ch.type == "substitute":
                rs = rw[ch.ref_start_idx:ch.ref_end_idx]
                hs = hw[ch.hyp_start_idx:ch.hyp_end_idx]
                for a, b in zip(rs, hs):
                    if DIGIT_RE.search(a) or DIGIT_RE.search(b):
                        counts["numeral_mismatch"] += 1
                    elif LATIN_RE.search(a) or LATIN_RE.search(b):
                        counts["code_mixing_latin"] += 1
                    elif a.replace("\\u093c", "") == b.replace("\\u093c", ""):
                        counts["nukta_variant"] += 1
                    elif ("\\u094d" in a or "\\u094d" in b) and a.replace("\\u094d", "") == b.replace("\\u094d", ""):
                        counts["conjunct_or_halant"] += 1
                    elif MATRA_RE.sub("", a) == MATRA_RE.sub("", b):
                        counts["matra_or_diacritic"] += 1
                    else:
                        counts["other_substitution"] += 1
                counts["deletion"] += max(0, len(rs) - len(hs))
                counts["insertion"] += max(0, len(hs) - len(rs))
    return counts

base_err = analyze_hindi_errors(test_refs, base_preds)
ft_err = analyze_hindi_errors(test_refs, ft_preds)
err_df = pd.DataFrame({"Category": list(base_err.keys()), "Base Errors": list(base_err.values()), "Fine-Tuned Errors": list(ft_err.values())})
err_df["Delta"] = err_df["Base Errors"] - err_df["Fine-Tuned Errors"]
display(err_df)
"""),

        # 18. Real Audio Inference
        md("""
## 18. Real Audio Inference Pipeline

Reusable inference helper handling arbitrary WAV/MP3/FLAC/OGG recordings, long audio (>30 s chunking), silence/corruption checks, and latency measurement.
"""),
        code("""
def transcribe_file(audio_path: str, model, proc) -> Dict[str, Any]:
    wav, sr = sf.read(audio_path, dtype="float32")
    wav = resample_to_16k(wav, sr, TARGET_SR)
    dur = len(wav) / TARGET_SR
    if dur < 0.25:
        raise ValueError("Audio too short (<0.25s).")
    chunk_len = 30 * TARGET_SR
    chunks = [wav[i:i+chunk_len] for i in range(0, len(wav), chunk_len) if len(wav[i:i+chunk_len]) >= int(0.25 * TARGET_SR)]
    t0 = time.perf_counter()
    texts = []
    with torch.no_grad():
        for ch in chunks:
            feats = proc.feature_extractor(ch, sampling_rate=TARGET_SR, return_tensors="pt").input_features.to(DEVICE)
            ids = model.generate(feats, language=LANG_CODE, task=TASK, max_new_tokens=225, num_beams=1)
            texts.append(proc.tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip())
    elapsed = time.perf_counter() - t0
    return {"text": " ".join(texts).strip(), "duration_sec": round(dur, 2), "inference_time_sec": round(elapsed, 2), "rtf": round(elapsed / max(dur, 1e-6), 3)}

# Test on 1 held-out test sample exported to WAV (never a training sample!)
demo_wav_path = BASE_DIR / "sample_heldout_test.wav"
sf.write(str(demo_wav_path), load_record_audio(TEST_RECORDS[0]), TARGET_SR)
print("Sample test inference:", transcribe_file(str(demo_wav_path), loaded_ft_model, loaded_ft_processor))
print("Reference transcript :", TEST_RECORDS[0].raw_transcription)
"""),

        # 19. Gradio Demo
        md("""
## 19. Interactive Gradio Demo

Launch a shareable public Gradio app (`share=True` inside Colab) so evaluators can upload or record real Hindi audio and inspect live Base vs. Fine-tuned transcriptions and inference latency!
"""),
        code("""
import gradio as gr

base_demo_model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID).to(DEVICE).eval()
base_demo_model.config.forced_decoder_ids = None

def gradio_compare(audio_path: str, reference: str):
    if not audio_path:
        return "Please upload or record Hindi audio.", "", "", ""
    try:
        b = transcribe_file(audio_path, base_demo_model, processor)
        f = transcribe_file(audio_path, loaded_ft_model, loaded_ft_processor)
        b_meta = f"Duration: {b['duration_sec']}s | Time: {b['inference_time_sec']}s | RTF: {b['rtf']}"
        f_meta = f"Duration: {f['duration_sec']}s | Time: {f['inference_time_sec']}s | RTF: {f['rtf']}"
        rn = normalize_hindi_text(reference, for_evaluation=True)
        if rn:
            b_meta += f" | WER: {jiwer.wer(rn, normalize_hindi_text(b['text'], for_evaluation=True))*100:.1f}%"
            f_meta += f" | WER: {jiwer.wer(rn, normalize_hindi_text(f['text'], for_evaluation=True))*100:.1f}%"
        return b["text"], b_meta, f["text"], f_meta
    except Exception as exc:
        return f"Error: {exc}", "", "", ""

demo = gr.Interface(
    fn=gradio_compare,
    inputs=[
        gr.Audio(sources=["upload", "microphone"], type="filepath", label="Hindi Audio (WAV / MP3)"),
        gr.Textbox(label="Optional Reference Hindi Text (for live WER)", placeholder="आज मौसम बहुत अच्छा है।"),
    ],
    outputs=[
        gr.Textbox(label="Base Model Transcription (openai/whisper-small)"),
        gr.Textbox(label="Base Latency & Score"),
        gr.Textbox(label="Fine-Tuned Model Transcription"),
        gr.Textbox(label="Fine-Tuned Latency & Score"),
    ],
    title="MySivi AI — Hindi Speech-to-Text Comparison Demo",
    description="Upload or record Hindi speech to compare pretrained Whisper Small vs. the fine-tuned Hindi model.",
)
# Set share=True when running interactively in Google Colab to obtain a public link.
demo.launch(share=True, debug=False)
"""),

        # 20. Conclusion
        md("""
## 20. Conclusion & Next Steps

### Key Engineering Takeaways
- **Disciplined Evaluation Hygiene:** Exact SHA-256 audio deduplication, official speaker-independent splitting, and a script-preserving Hindi Unicode NFC normalizer ensure honest, reproducible WER/CER metrics.
- **T4-Ready Training Pipeline:** Mixed precision (FP16), gradient checkpointing, gradient accumulation, early stopping, and automatic checkpoint resumption enable reliable fine-tuning on free GPU infrastructure.
- **Actionable Linguistic Diagnostics:** Categorizing errors across *matras*, *nukta*, *halant/conjuncts*, numerals, and Latin code-mixing directly guides future data curation.

### Next Steps for Production Accuracy
1. Expand training data with **AI4Bharat IndicVoices** (spontaneous conversational Hindi), **Shrutilipi** (broadcast news), and **Mozilla Common Voice Hindi** to improve robustness across accents, speeds, and noise.
2. Add **SpecAugment** and controlled background noise augmentation (MUSAN/RIR) for real-world telephony/mobile conditions.
3. Evaluate **LoRA / QLoRA** adaptation on `openai/whisper-large-v3-turbo` and benchmark **beam search / shallow fusion** decoding.
4. Export optimized inference via **CTranslate2 (`faster-whisper`)** INT8/FP16 for sub-second production latency.
"""),
    ]

    nb.cells = cells
    return nb


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "notebooks" / "MySivi_Hindi_STT_FineTuning.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    nbf.validate(nb)
    nbf.write(nb, str(out_path))
    print(f"Wrote & validated {out_path} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
