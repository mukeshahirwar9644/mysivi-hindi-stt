# Sample Audio Directory

Audio files (`.wav`, `.mp3`, `.flac`) placed here are ignored by `.gitignore` to keep the Git repository lightweight.

When `scripts/run_smoke_and_demo.py` runs, it exports 5 diverse **held-out FLEURS Hindi test utterances** (never seen during training) to this folder for reproducible local CLI and Gradio testing.

To record your own real-world evaluation clips for the demo video, include examples covering:
1. Normal Hindi conversation
2. Faster / slower speaking speed
3. Different speakers (gender/age/accent)
4. Hindi–English code-mixed speech (Hinglish)
5. Background noise
