# MySivi AI — Final Submission Checklist

Use this checklist before replying to the MySivi AI recruitment team. **Never submit private/restricted links or unverified placeholder metrics.**

## Required Deliverables

- [ ] **1. Public Google Colab Notebook Link**
  - Upload `notebooks/MySivi_Hindi_STT_FineTuning.ipynb` to Google Drive or GitHub.
  - Open in Colab → **Runtime → Change runtime type → T4 GPU**.
  - Run **Runtime → Run all** so real GPU training completes and all cell outputs/plots are saved.
  - Share → **Anyone with the link → Viewer** (verify in an incognito browser window!).
  - Paste URL here: `______________________________`

- [ ] **2. Public Working Demo Video Link (3–5 minutes)**
  - Follow `submission/VIDEO_RECORDING_GUIDE.md`.
  - Upload to YouTube (Unlisted), Loom, or Google Drive (**Anyone with the link → Viewer**).
  - Verify playback in an incognito browser window!
  - Paste URL here: `______________________________`

- [ ] **3. Research Report (PDF & Editable DOCX)**
  - `reports/MySivi_Hindi_STT_Research_Report.pdf`
  - `reports/MySivi_Hindi_STT_Research_Report.docx`
  - Update the Fine-Tuned Results table inside the report with your completed Colab T4 GPU metrics if you ran full GPU training after local CPU verification.

- [ ] **4. Python Source Code & GitHub Repository**
  - Push `mysivi-hindi-stt/` to a public GitHub repo (`.gitignore` already excludes `data_cache/`, `checkpoints/`, and model weights).
  - Confirm repo includes `src/`, `configs/training_config.yaml`, `tests/`, `results/`, `notebooks/`, `reports/`, `requirements.txt`, and `README.md`.
  - Verify no large `.safetensors`, `.bin`, or `.parquet` files are committed.
  - Paste GitHub URL here: `______________________________`

- [ ] **5. Requirements File**
  - `requirements.txt` verified against a clean environment.

- [ ] **6. README with Execution Instructions**
  - `README.md` covers setup, dataset download, training, checkpoint loading, evaluation, and Gradio launch.

- [ ] **7. Actual Evaluation Results**
  - `results/metrics.json` (Base model measured metrics verified; update after Colab T4 fine-tuning run)
  - `results/comparison.csv` (per-utterance audit log)
  - `results/training_curves.png` (generated automatically on Colab T4 training completion)

## How to Publish the Colab Notebook Publicly
1. Push your repo to GitHub (or upload the `.ipynb` file to Google Drive).
2. If using GitHub: open `https://colab.research.google.com/github/<USERNAME>/<REPO>/blob/main/notebooks/MySivi_Hindi_STT_FineTuning.ipynb` directly!
3. If using Google Drive: right-click the notebook → **Share → General access: Anyone with the link (Viewer)** → copy link.

## How to Publish the Demo Video Publicly
1. Record screen + mic audio with OBS Studio, Loom, or Windows Game Bar (`Win + G`).
2. Upload to **YouTube (Unlisted)** or **Google Drive (Anyone with the link → Viewer)**.
3. Test the copied link inside an Incognito/Private tab to confirm zero login or permission walls.
