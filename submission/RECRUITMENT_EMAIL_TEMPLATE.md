# Email Reply Template — MySivi AI Recruitment Team

**Subject:** AI Engineer Intern Assignment Submission — Hindi Speech-to-Text Fine-Tuning (`openai/whisper-small`)

---

Dear MySivi AI Team,

Thank you for the opportunity to work on the Hindi Speech-to-Text fine-tuning assignment. I have completed and documented an end-to-end, reproducible project built around **OpenAI Whisper Small (`openai/whisper-small`)** and **Google FLEURS Hindi (`hi_in`)**.

### Submission Links & Deliverables
- **Public Google Colab Notebook:** https://colab.research.google.com/github/mukeshahirwar9644/mysivi-hindi-stt/blob/main/notebooks/MySivi_Hindi_STT_FineTuning.ipynb
- **Public Demo Video (Gradio + Real Hindi Audio):** https://drive.google.com/file/d/1tx_jsMymjrACasAjDRKXRV7ljUY106sk/view?usp=sharing
- **GitHub Repository (Source Code, Tests, Configs, Results):** https://github.com/mukeshahirwar9644/mysivi-hindi-stt
- **Research Report (PDF):** https://github.com/mukeshahirwar9644/mysivi-hindi-stt/blob/main/reports/MySivi_Hindi_STT_Research_Report.pdf (also attached)

### Project Highlights
- **Model Selection & Research:** Benchmarked `whisper-base`, `whisper-small`, `whisper-medium`, `whisper-large-v3-turbo`, `indicwav2vec-hindi`, and `indicconformer-hindi` across accuracy, VRAM, fine-tuning complexity, license, and inference speed before selecting `openai/whisper-small` (244M, MIT License).
- **Data Hygiene & Leakage Prevention:** Resampled to 16 kHz mono, filtered invalid/corrupted/>30s recordings, enforced script-preserving Devanagari NFC Unicode normalization (keeping *matras*, *halant*, *anusvara*, and conjuncts intact), and verified zero SHA-256 audio fingerprint overlap across splits.
- **Reproducible Evaluation:** Evaluated base and fine-tuned models identically on the untouched held-out test set using `jiwer` for WER, CER, S/D/I breakdown, and Hindi-specific error categorization (*matras*, *nukta*, conjuncts, numerals, and code-mixing).
- **Summary Metrics (`google/fleurs` `hi_in`, all `417` untouched test clips):**
  - Base Model (`openai/whisper-small`): **WER = `66.29%` | CER = `33.60%`** (`4,916` S / `739` D / `1,143` I / `4,600` H)
  - Fine-Tuned Model (`checkpoint-10`): **WER = `53.65%` | CER = `23.68%`** (`4,476` S / `537` D / `489` I / `5,242` H)
  - Relative Improvement: **WER `+19.07%` (`-12.64` pts) | CER `+29.52%` (`-9.92` pts)** *(hallucination/insertion errors reduced by 57.2%)*
  - *(Note: Update these numbers if you run the full 2,000-step Kaggle T4 x2 GPU training pass!)*
- **Interactive Demo & Engineering Rigor:** Includes a Gradio UI supporting audio upload and live microphone recording, automated unit tests (`pytest`), checkpoint resume support, and full reproducibility configs.

Please let me know if you need any additional details or would like to walk through any part of the implementation. I look forward to hearing from you.

Best regards,  
`Mukesh Ahirwar`  
`6265235345`  
`https://github.com/mukeshahirwar9644`
