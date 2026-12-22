"""Speech recognition with faster-whisper (Whisper large-v3-turbo by default).

Each utterance is language-detected but restricted to the languages you speak in
meetings (Arabic and English by default), so Gulf Arabic is not mistaken for Persian
or Urdu. Technical terms are passed as hot words, and common Arabic-letter spellings
of English IT terms are corrected afterwards.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Settings, models_dir
from .gpu import pick_device, register_cuda_dlls
from .vocab import apply_corrections, hotwords_string

log = logging.getLogger(__name__)

# Phrases Whisper invents on silence/noise (mostly from subtitled videos).
HALLUCINATIONS = [
    "اشترك في القناة", "اشتركوا في القناة", "ترجمة نانسي قنقر", "شكرا للمشاهدة", "شكرًا للمشاهدة",
    "سبحان الله وبحمده", "نشكركم على المشاهدة", "Thanks for watching", "Thank you for watching",
    "Subtitles by", "Please subscribe", "amara.org", "MBC", "موسيقى",
]


@dataclass
class AsrResult:
    text: str
    lang: str
    lang_prob: float


def whisper_model_path(name: str) -> str:
    """A local folder, or a model downloaded by setup_models into models/whisper-<name>."""
    p = Path(name)
    if p.is_dir():
        return str(p)
    local = models_dir() / f"whisper-{name}"
    if (local / "model.bin").exists():
        return str(local)
    return name  # faster-whisper will download it (only during setup / online)


class Transcriber:
    def __init__(self, settings: Settings, terms: list[str], corrections: dict[str, str]):
        register_cuda_dlls()
        from faster_whisper import WhisperModel

        self.settings = settings
        self.corrections = corrections
        self.hotwords = hotwords_string(terms)
        self.device = pick_device(settings.device)
        path = whisper_model_path(settings.whisper_model)
        try:
            ct = "float16" if self.device == "cuda" else "int8"
            self.model = WhisperModel(path, device=self.device, compute_type=ct,
                                      download_root=str(models_dir() / "hf"))
            self._warm_up()  # CUDA library problems only show up on first use
        except Exception as e:
            if self.device != "cuda":
                raise
            log.warning("CUDA load failed (%s); falling back to CPU", e)
            self.device = "cpu"
            self.model = WhisperModel(path, device="cpu", compute_type="int8",
                                      download_root=str(models_dir() / "hf"))
        log.info("Whisper %s on %s", path, self.device)

    def _warm_up(self) -> None:
        segs, _ = self.model.transcribe(np.zeros(16000, np.float32), language="en", without_timestamps=True)
        list(segs)

    def _pick_language(self, audio: np.ndarray, languages: list[str] | None = None) -> tuple[str, float]:
        allowed = languages or self.settings.spoken_languages or ["ar", "en"]
        if len(allowed) == 1:
            return allowed[0], 1.0
        _, _, all_probs = self.model.detect_language(audio)
        probs = merge_lookalikes(dict(all_probs), allowed)
        best = max(allowed, key=lambda l: probs.get(l, 0.0))
        return best, probs.get(best, 0.0)

    def transcribe(self, audio: np.ndarray, languages: list[str] | None = None) -> AsrResult | None:
        """``languages`` limits the choice for this utterance (default: the languages in Settings)."""
        if len(audio) < 16000 * 0.3:
            return None
        lang, prob = self._pick_language(audio, languages)
        segments, _ = self.model.transcribe(
            audio, language=lang, task="transcribe", beam_size=self.settings.beam_size,
            vad_filter=False, condition_on_previous_text=False, without_timestamps=True,
            hotwords=self.hotwords, temperature=[0.0, 0.2, 0.4],
            no_speech_threshold=0.6, log_prob_threshold=-1.0, compression_ratio_threshold=2.4,
        )
        parts = []
        for s in segments:
            if s.no_speech_prob > 0.7 and s.avg_logprob < -0.8:
                continue
            parts.append(s.text.strip())
        text = clean_text(" ".join(parts))
        if not text:
            return None
        text = apply_corrections(text, self.corrections)
        return AsrResult(text=text, lang=lang, lang_prob=prob)


def merge_lookalikes(probs: dict[str, float], allowed: list[str]) -> dict[str, float]:
    """Spoken Urdu and Hindi sound alike, so Whisper often splits Urdu between them (and Punjabi
    or Sindhi). When Urdu is expected and those are not, their probability counts as Urdu."""
    if "ur" in allowed:
        probs["ur"] = probs.get("ur", 0.0) + sum(probs.get(l, 0.0) for l in ("hi", "pa", "sd") if l not in allowed)
    return probs


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    for h in HALLUCINATIONS:
        if h.lower() in text.lower() and len(text) < len(h) + 25:
            return ""
    # collapse a phrase repeated 3+ times (a classic Whisper loop)
    text = re.sub(r"(\b.{4,40}?)(?:\s*\1){2,}", r"\1", text)
    if re.fullmatch(r"[\W\d_]*", text):
        return ""
    return text
