"""Offline text-to-speech for the Conversation tab.

* Arabic and English: Supertonic 3 (sherpa-onnx, 10 voices, 44.1 kHz).
* Urdu: Piper "fasih" (sherpa-onnx, one male voice, 22 kHz). Supertonic has no Urdu.

Both run on the CPU so the GPU stays free for speech recognition and translation.
Voices are downloaded once (about 200 MB) by setup_models or from the Conversation tab.
"""
from __future__ import annotations

import hashlib
import logging
import re
import shutil
import tarfile
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from .config import models_dir

log = logging.getLogger(__name__)

RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models"
SUPERTONIC = "sherpa-onnx-supertonic-3-tts-int8-2026-05-11"
PIPER_URDU = "vits-piper-ur_PK-fasih-medium"
# folder -> (sha256 of the .tar.bz2, files that must exist)
PACKAGES = {
    SUPERTONIC: ("82fa96f91c4ef8abaae3a14a3f4153facf88bed821d1f7331cec2700f432c427",
                 ["duration_predictor.int8.onnx", "text_encoder.int8.onnx", "vector_estimator.int8.onnx",
                  "vocoder.int8.onnx", "tts.json", "unicode_indexer.bin", "voice.bin"]),
    PIPER_URDU: ("de64e03109f3c896b7cf910db6d9ffd2703e3d665580d9a19bedbf3e0760d0e4",
                 ["ur_PK-fasih-medium.onnx", "tokens.txt", "espeak-ng-data/phontab"]),
}
SPEAKER_IDS = {"female": 0, "male": 8}   # Supertonic voices used for Arabic and English
STEPS = 5                                # Supertonic quality steps; 8 was no clearer in tests, only slower


# ---------------------------------------------------------------------- download
def missing_voices() -> list[str]:
    return [name for name, (_, files) in PACKAGES.items()
            if not all((models_dir() / name / f).exists() for f in files)]


def download_voices(progress: Callable[[str], None] = print) -> None:
    """Download whatever is missing (needs internet once)."""
    for name in missing_voices():
        _download_package(name, PACKAGES[name][0], progress)


def _download_package(name: str, sha256: str, progress: Callable[[str], None]) -> None:
    md = models_dir()
    archive, staging = md / f"{name}.tar.bz2.part", md / f"{name}.unpack"
    try:
        digest, done, shown = hashlib.sha256(), 0, -1
        with urllib.request.urlopen(f"{RELEASE}/{name}.tar.bz2", timeout=60) as r, open(archive, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            while block := r.read(1 << 20):
                f.write(block)
                digest.update(block)
                done += len(block)
                pct = done * 100 // total if total else 0
                if pct // 10 != shown:
                    shown = pct // 10
                    progress(f"Downloading voices: {name} {pct}%")
        if digest.hexdigest() != sha256:
            raise RuntimeError(f"The download of {name} is damaged. Please try again.")
        progress(f"Unpacking {name}…")
        shutil.rmtree(staging, ignore_errors=True)
        with tarfile.open(archive, "r:bz2") as t:
            t.extractall(staging, filter="data")
        shutil.rmtree(md / name, ignore_errors=True)
        (staging / name).replace(md / name)
    finally:
        archive.unlink(missing_ok=True)
        shutil.rmtree(staging, ignore_errors=True)


# ---------------------------------------------------------------------- text preparation
_URDU_NUMBERS = {
    0: "صفر", 1: "ایک", 2: "دو", 3: "تین", 4: "چار", 5: "پانچ", 6: "چھ", 7: "سات", 8: "آٹھ", 9: "نو",
    10: "دس", 11: "گیارہ", 12: "بارہ", 13: "تیرہ", 14: "چودہ", 15: "پندرہ", 16: "سولہ", 17: "سترہ",
    18: "اٹھارہ", 19: "انیس", 20: "بیس",
}
_EASTERN_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def speakable(text: str, lang: str) -> str:
    """Write numbers as words where the voice reads digits badly."""
    text = text.translate(_EASTERN_DIGITS)
    text = re.sub(r"(?<=\d)[,٬](?=\d{3})", "", text)
    if lang == "ar":
        try:
            from num2words import num2words
        except ImportError:     # incomplete installation: digits are better than no voice at all
            log.warning("num2words is not installed; numbers are read as digits")
            return text

        def word(m: re.Match) -> str:
            try:
                return num2words(int(m.group()), lang="ar").replace(" و ", " و")
            except (NotImplementedError, OverflowError, ValueError):
                return m.group()
        # leave times, versions, IP addresses and codes such as 10:30 or 27001-A alone
        return re.sub(r"(?<![\w.:/-])\d{1,9}(?![\w:/-]|\.\d)", word, text)
    if lang == "ur":
        return re.sub(r"(?<![\w.:/-])\d{1,2}(?![\w:/-]|\.\d)",
                      lambda m: _URDU_NUMBERS.get(int(m.group()), m.group()), text)
    return text


def spoken_chunks(text: str, max_words: int = 25) -> list[str]:
    """Sentence-sized pieces, so the first one can be heard while the next is prepared."""
    out: list[str] = []
    for sent in re.split(r"(?<=[.!?؟۔])\s+", text.strip()):
        words = sent.split()
        for i in range(0, len(words), max_words):
            out.append(" ".join(words[i:i + max_words]))
    return [s for s in out if re.search(r"\w", s)]


# ---------------------------------------------------------------------- engine
@dataclass
class Speech:
    samples: np.ndarray   # float32 mono
    samplerate: int

    @property
    def seconds(self) -> float:
        return len(self.samples) / self.samplerate


class VoiceEngine:
    def __init__(self, threads: int = 4):
        import sherpa_onnx as so

        self._so = so
        self._lock = threading.Lock()
        md = models_dir()
        if missing := missing_voices():
            raise FileNotFoundError(f"Voices not downloaded yet: {', '.join(missing)}")

        d = md / SUPERTONIC
        self._supertonic = self._load(so.OfflineTtsModelConfig(
            supertonic=so.OfflineTtsSupertonicModelConfig(
                duration_predictor=str(d / "duration_predictor.int8.onnx"),
                text_encoder=str(d / "text_encoder.int8.onnx"),
                vector_estimator=str(d / "vector_estimator.int8.onnx"),
                vocoder=str(d / "vocoder.int8.onnx"), tts_json=str(d / "tts.json"),
                unicode_indexer=str(d / "unicode_indexer.bin"), voice_style=str(d / "voice.bin")),
            num_threads=threads))
        d = md / PIPER_URDU
        self._urdu = self._load(so.OfflineTtsModelConfig(
            # calmer than the model's defaults: far fewer misheard words in tests
            vits=so.OfflineTtsVitsModelConfig(
                model=str(d / "ur_PK-fasih-medium.onnx"), lexicon="", tokens=str(d / "tokens.txt"),
                data_dir=str(d / "espeak-ng-data"), noise_scale=0.33, noise_scale_w=0.4, length_scale=1.0),
            num_threads=threads))

    def _load(self, model):
        return self._so.OfflineTts(self._so.OfflineTtsConfig(model=model))

    def synthesize(self, text: str, lang: str, voice: str = "female", speed: float = 1.0) -> Speech:
        text = speakable(text, lang)
        with self._lock:
            if lang == "ur":
                a = self._urdu.generate(text, sid=0, speed=speed)
            else:
                g = self._so.GenerationConfig()
                g.sid, g.num_steps, g.speed = SPEAKER_IDS.get(voice, 0), STEPS, 1.05 * speed
                g.extra = {"lang": lang}
                a = self._supertonic.generate(text, g)
        samples = np.asarray(a.samples, dtype=np.float32)
        if not len(samples):
            raise RuntimeError(f"No sound could be made for: {text[:60]}")
        return Speech(samples, int(a.sample_rate))

    def stream(self, text: str, lang: str, voice: str = "female", speed: float = 1.0) -> Iterator[Speech]:
        for chunk in spoken_chunks(text):
            yield self.synthesize(chunk, lang, voice, speed)
