# Demo Video Recording Guide (3–5 Minutes)

Record a crisp, well-paced walkthrough showing real working Hindi Speech-to-Text inference—no slides-only talk.

## Pre-Recording Setup
- Open the **Gradio demo** (`python -m src.app --finetuned-model <your_best_model_dir>` or the Colab public Gradio link).
- Prepare **5 real Hindi audio recordings** (NOT from the training set!):
  1. **Normal Hindi conversation** (clear, everyday speech, ~5–10 s)
  2. **Different speaking speed** (fast or slow Hindi delivery, ~5–10 s)
  3. **Different speaker** (different gender/age/accent from sample 1, ~5–10 s)
  4. **Hindi–English code-mixed speech** (e.g., *"आज मेरी AI engineering meeting है और model accuracy अच्छी आई।"*)
  5. **Background noise** (fan, street, or room ambience while speaking Hindi)
- Keep `results/metrics.json`, `results/comparison.csv`, and `results/training_curves.png` open in adjacent tabs.

## Shot-by-Shot Script

| Time | What to Show | Talking Points |
|---|---|---|
| **0:00 – 0:30** | Title / GitHub Repo / Notebook overview | Introduce yourself, the assignment goal, why you selected `openai/whisper-small` (244M, MIT) and `google/fleurs` (`hi_in`, CC BY 4.0). |
| **0:30 – 1:00** | Data Hygiene & Hindi Normalization | Highlight 16 kHz mono resampling, SHA-256 audio leakage verification (0 overlap across splits), and script-preserving Devanagari NFC normalization. |
| **1:00 – 1:45** | Training Curves & Metrics Table | Walk through `training_curves.png`, **Base vs. Fine-tuned WER & CER**, and relative improvement %. Mention the exact error breakdown (S/D/I) and Hindi error categories (matras, nukta, conjuncts). |
| **1:45 – 3:30** | **Live Gradio Demo (All 5 Real Recordings)** | Upload/record audio live. Show **Base Model** output vs. **Fine-tuned Model** output side by side, highlighting inference latency/RTF and improved Hindi accuracy. Include the optional reference transcript box on at least one clip to show live WER/CER! |
| **3:30 – 4:15** | Error Case & Robustness Handling | Show one challenging clip (code-mixing or noisy audio) AND briefly upload an invalid/silent clip to demonstrate graceful error handling. |
| **4:15 – 4:45** | Wrap-Up & Production Roadmap | Mention future scaling with IndicVoices/Shrutilipi, SpecAugment, and `faster-whisper` (CTranslate2) INT8 deployment. |

## Quality Checklist
- 1080p screen capture, readable font size (zoom browser to 110–125%).
- Test microphone gain before recording so both narration and played Hindi clips are clear.
- Verify public link opens in an Incognito window with zero access requests.
