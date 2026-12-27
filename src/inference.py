"""Real-audio Hindi Speech-to-Text inference pipeline.

Supports:
- Local WAV/MP3/FLAC/OGG files, raw bytes, or (numpy_array, sample_rate) tuples
- Automatic resampling to 16 kHz mono float32
- Long-audio chunking (>30 s) using 30-second sliding windows
- Graceful handling of silent, empty, or corrupted audio
- Base and fine-tuned Hugging Face Whisper checkpoints
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from .preprocessing import TARGET_SAMPLE_RATE, is_valid_audio, load_audio


@dataclass
class TranscriptionOutput:
    """Structured inference result returned by ``HindiASRTranscriber``."""

    text: str
    model_id: str
    audio_duration_sec: float
    inference_time_sec: float
    rtf: float
    device: str
    num_chunks: int


class HindiASRTranscriber:
    """Wrapper around Hugging Face Whisper models for reliable Hindi transcription."""

    def __init__(
        self,
        model_id_or_path: str = "openai/whisper-small",
        *,
        language: str = "hi",
        task: str = "transcribe",
        device: str = "auto",
        chunk_length_sec: float = 30.0,
        max_audio_duration_sec: float = 300.0,
        num_beams: int = 1,
    ) -> None:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.model_id = str(model_id_or_path)
        self.language = language
        self.task = task
        self.chunk_length_sec = float(chunk_length_sec)
        self.max_audio_duration_sec = float(max_audio_duration_sec)
        self.num_beams = int(num_beams)

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.processor = WhisperProcessor.from_pretrained(
            self.model_id, language="Hindi", task=self.task
        )
        self.model = WhisperForConditionalGeneration.from_pretrained(
            self.model_id, torch_dtype=self.dtype
        )
        if hasattr(self.model.config, "forced_decoder_ids"):
            self.model.config.forced_decoder_ids = None
        if hasattr(self.model, "generation_config") and self.model.generation_config is not None:
            self.model.generation_config.language = self.language
            self.model.generation_config.task = self.task
            self.model.generation_config.forced_decoder_ids = None
        self.model.to(self.device)
        self.model.eval()

    def _chunk_waveform(self, waveform: np.ndarray, sr: int) -> List[np.ndarray]:
        chunk_samples = int(self.chunk_length_sec * sr)
        if waveform.shape[0] <= chunk_samples:
            return [waveform]
        chunks: List[np.ndarray] = []
        for start in range(0, waveform.shape[0], chunk_samples):
            segment = waveform[start : start + chunk_samples]
            if segment.shape[0] >= int(0.25 * sr):
                chunks.append(segment)
        return chunks

    def transcribe(
        self,
        audio_input: Union[str, Path, bytes, Tuple[np.ndarray, int]],
        *,
        max_new_tokens: int = 225,
    ) -> TranscriptionOutput:
        """Transcribe Hindi speech audio and report timing statistics."""
        import torch

        sample = load_audio(audio_input, target_sr=TARGET_SAMPLE_RATE)
        ok, reason = is_valid_audio(
            sample,
            min_duration_sec=0.25,
            max_duration_sec=self.max_audio_duration_sec,
            min_rms=1e-5,
        )
        if not ok:
            raise ValueError(
                f"Invalid audio input ({reason}): duration={sample.duration_sec:.2f}s "
                f"(allowed 0.25s–{self.max_audio_duration_sec:.0f}s)."
            )

        chunks = self._chunk_waveform(sample.array, sample.sampling_rate)
        t0 = time.perf_counter()
        texts: List[str] = []

        with torch.no_grad():
            for chunk in chunks:
                inputs = self.processor.feature_extractor(
                    chunk,
                    sampling_rate=sample.sampling_rate,
                    return_tensors="pt",
                )
                input_features = inputs.input_features.to(self.device, dtype=self.dtype)
                try:
                    predicted_ids = self.model.generate(
                        input_features,
                        language=self.language,
                        task=self.task,
                        max_new_tokens=max_new_tokens,
                        num_beams=self.num_beams,
                    )
                except TypeError:
                    forced_ids = self.processor.get_decoder_prompt_ids(
                        language=self.language, task=self.task
                    )
                    predicted_ids = self.model.generate(
                        input_features,
                        forced_decoder_ids=forced_ids,
                        max_new_tokens=max_new_tokens,
                        num_beams=self.num_beams,
                    )
                decoded = self.processor.tokenizer.batch_decode(
                    predicted_ids, skip_special_tokens=True
                )[0].strip()
                if decoded:
                    texts.append(decoded)

        elapsed = time.perf_counter() - t0
        full_text = " ".join(texts).strip()
        rtf = elapsed / max(sample.duration_sec, 1e-6)
        return TranscriptionOutput(
            text=full_text,
            model_id=self.model_id,
            audio_duration_sec=round(sample.duration_sec, 3),
            inference_time_sec=round(elapsed, 3),
            rtf=round(rtf, 3),
            device=self.device,
            num_chunks=len(chunks),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe a Hindi audio file with Whisper.")
    parser.add_argument("--audio", required=True, help="Path to WAV/MP3/FLAC/OGG audio file.")
    parser.add_argument("--model", default="openai/whisper-small", help="Base or fine-tuned model ID/path.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--num-beams", type=int, default=1)
    args = parser.parse_args()

    transcriber = HindiASRTranscriber(args.model, device=args.device, num_beams=args.num_beams)
    result = transcriber.transcribe(args.audio)
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
