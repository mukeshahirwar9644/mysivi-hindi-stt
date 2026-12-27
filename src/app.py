"""Interactive Gradio demo for Hindi Speech-to-Text (Base vs Fine-tuned).

Launch locally:
    python -m src.app --base-model openai/whisper-small --finetuned-model checkpoints/whisper-small-hindi/best_model

Features:
- Upload WAV/MP3/FLAC/OGG audio OR record directly via microphone
- Side-by-side Base vs Fine-tuned Hindi transcription
- Inference latency, audio duration, and Real-Time Factor (RTF)
- Optional reference transcript for instant WER / CER calculation
- Graceful error handling for invalid, empty, or silent audio
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr
import jiwer

from .inference import HindiASRTranscriber
from .preprocessing import normalize_hindi_text

_BASE_CACHE: dict[str, HindiASRTranscriber] = {}
_FT_CACHE: dict[str, HindiASRTranscriber] = {}


def _get_transcriber(model_id: str, cache: dict[str, HindiASRTranscriber]) -> HindiASRTranscriber:
    if model_id not in cache:
        cache[model_id] = HindiASRTranscriber(model_id)
    return cache[model_id]


def _score_pair(reference: str, prediction: str) -> str:
    ref_n = normalize_hindi_text(reference, for_evaluation=True)
    if not ref_n:
        return "—"
    pred_n = normalize_hindi_text(prediction, for_evaluation=True)
    wer_val = jiwer.wer(ref_n, pred_n) * 100.0
    cer_val = jiwer.cer(ref_n, pred_n) * 100.0
    return f"WER: {wer_val:.2f}%  |  CER: {cer_val:.2f}%"


def build_demo(
    base_model_id: str = "openai/whisper-small",
    finetuned_model_path: Optional[str] = None,
) -> gr.Blocks:
    has_ft = bool(finetuned_model_path and Path(finetuned_model_path).exists())
    ft_label = (
        f"Fine-tuned Model (`{finetuned_model_path}`)"
        if has_ft
        else "Fine-tuned Model (not yet loaded — point `--finetuned-model` to your trained checkpoint)"
    )

    def run_inference(
        audio_path: Optional[str],
        reference_text: str,
    ) -> Tuple[str, str, str, str, str]:
        if not audio_path:
            msg = "⚠️ कृपया पहले कोई हिंदी ऑडियो अपलोड या रिकॉर्ड करें। (Please upload or record an audio file.)"
            return msg, "", msg, "", "No audio provided."

        # Base model inference
        try:
            base_asr = _get_transcriber(base_model_id, _BASE_CACHE)
            base_out = base_asr.transcribe(audio_path)
            base_text = base_out.text or "(empty transcription)"
            base_stats = (
                f"Duration: {base_out.audio_duration_sec:.2f}s | "
                f"Time: {base_out.inference_time_sec:.2f}s | "
                f"RTF: {base_out.rtf:.2f} | Device: {base_out.device} | "
                f"Score: {_score_pair(reference_text, base_out.text)}"
            )
        except Exception as exc:
            return f"Error: {exc}", "Failed", "", "", f"Audio validation/base error: {exc}"

        # Fine-tuned model inference (when checkpoint exists)
        if not has_ft or finetuned_model_path is None:
            ft_text = (
                "Fine-tuned checkpoint not found locally yet. "
                "Run training on Colab T4 (notebooks/MySivi_Hindi_STT_FineTuning.ipynb) "
                "and pass --finetuned-model <path> to enable side-by-side comparison."
            )
            ft_stats = "Awaiting fine-tuned checkpoint."
            status = "Base model transcription complete."
            return base_text, base_stats, ft_text, ft_stats, status

        try:
            ft_asr = _get_transcriber(finetuned_model_path, _FT_CACHE)
            ft_out = ft_asr.transcribe(audio_path)
            ft_text = ft_out.text or "(empty transcription)"
            ft_stats = (
                f"Duration: {ft_out.audio_duration_sec:.2f}s | "
                f"Time: {ft_out.inference_time_sec:.2f}s | "
                f"RTF: {ft_out.rtf:.2f} | Device: {ft_out.device} | "
                f"Score: {_score_pair(reference_text, ft_out.text)}"
            )
            status = "Side-by-side Base vs Fine-tuned transcription complete."
        except Exception as exc:
            ft_text = f"Error loading/running fine-tuned model: {exc}"
            ft_stats = "Failed"
            status = f"Fine-tuned error: {exc}"

        return base_text, base_stats, ft_text, ft_stats, status

    with gr.Blocks(title="MySivi AI — Hindi Speech-to-Text Demo") as demo:
        gr.Markdown(
            "# MySivi AI — Hindi Speech-to-Text (Whisper Small)\n"
            "Upload a WAV/MP3/FLAC/OGG file or record Hindi speech directly using your microphone. "
            "Compare the **pretrained base model** against the **fine-tuned Hindi model** side by side."
        )
        with gr.Row():
            audio_input = gr.Audio(
                sources=["upload", "microphone"],
                type="filepath",
                label="Hindi Audio Input (WAV / MP3 / FLAC / OGG)",
            )
            ref_input = gr.Textbox(
                label="Optional Reference Hindi Transcript (for live WER/CER)",
                placeholder="उदाहरण: आज मौसम बहुत सुहावना है।",
                lines=4,
            )
        submit_btn = gr.Button("Transcribe Hindi Audio", variant="primary")
        status_box = gr.Textbox(label="Status", interactive=False)

        with gr.Row():
            with gr.Column():
                gr.Markdown(f"### Base Model (`{base_model_id}`)")
                base_out_box = gr.Textbox(label="Base Transcription", lines=4)
                base_stats_box = gr.Textbox(label="Base Latency & Metrics", interactive=False)
            with gr.Column():
                gr.Markdown(f"### {ft_label}")
                ft_out_box = gr.Textbox(label="Fine-tuned Transcription", lines=4)
                ft_stats_box = gr.Textbox(label="Fine-tuned Latency & Metrics", interactive=False)

        submit_btn.click(
            fn=run_inference,
            inputs=[audio_input, ref_input],
            outputs=[base_out_box, base_stats_box, ft_out_box, ft_stats_box, status_box],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Gradio demo for Hindi Speech-to-Text.")
    parser.add_argument("--base-model", default="openai/whisper-small")
    parser.add_argument("--finetuned-model", default="checkpoints/whisper-small-hindi/best_model")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    demo = build_demo(args.base_model, args.finetuned_model)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
