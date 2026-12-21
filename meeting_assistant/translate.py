"""Offline translation with Meta NLLB-200 (1.3B distilled, CTranslate2 int8).

Arabic -> English and Urdu, English -> Arabic and Urdu. Runs on the GPU when
available, otherwise on the CPU. Model licence: CC-BY-NC 4.0 (fine for personal use).
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

from .config import LANGUAGES, Settings, models_dir
from .gpu import pick_device, register_cuda_dlls

log = logging.getLogger(__name__)

def translation_model_path(name: str) -> Path:
    p = Path(name)
    return p if p.is_dir() else models_dir() / name


def split_sentences(text: str, max_words: int = 60) -> list[str]:
    """Split on sentence punctuation; hard-wrap very long unpunctuated speech."""
    pieces = [p.strip() for p in re.split(r"(?<=[.!?؟])\s+", text) if p.strip()]
    out = []
    for p in pieces:
        words = p.split()
        for i in range(0, len(words), max_words):
            out.append(" ".join(words[i:i + max_words]))
    return out


def tidy(text: str) -> str:
    """NLLB sometimes puts spaces before punctuation ("Sunday ." -> "Sunday.")."""
    text = re.sub(r"\s+([.,!?;:،؟؛)])", r"\1", text)
    return re.sub(r"([(])\s+", r"\1", text).strip()


class Translator:
    def __init__(self, settings: Settings):
        register_cuda_dlls()
        import ctranslate2
        import tokenizers

        path = translation_model_path(settings.translation_model)
        if not (path / "model.bin").exists():
            raise FileNotFoundError(f"Translation model not found in {path}. Run setup.bat first.")
        self.device = pick_device(settings.device)
        try:
            self.model = ctranslate2.Translator(
                str(path), device=self.device,
                compute_type="int8_float16" if self.device == "cuda" else "int8")
            self.model.translate_batch([["eng_Latn", "▁hi", "</s>"]], target_prefix=[["arb_Arab"]],
                                       max_decoding_length=4)  # surfaces CUDA problems now
        except Exception as e:
            log.warning("Translator on %s failed (%s); using CPU", self.device, e)
            self.device = "cpu"
            self.model = ctranslate2.Translator(str(path), device="cpu", compute_type="int8")
        self.tok = tokenizers.Tokenizer.from_file(str(path / "tokenizer.json"))

    def _encode(self, text: str, src: str) -> list[str]:
        toks = self.tok.encode(text, add_special_tokens=False).tokens
        info = LANGUAGES[src]
        return [info.get("nllb_src", info["nllb"]), *toks, "</s>"]

    def _decode(self, tokens: list[str]) -> str:
        ids = [self.tok.token_to_id(t) for t in tokens]
        ids = [i for i in ids if i is not None]
        return self.tok.decode(ids, skip_special_tokens=True).strip()

    def translate(self, text: str, src: str, tgt: str) -> str:
        if src == tgt or not text.strip():
            return text
        sents = split_sentences(text)
        batch = [self._encode(s, src) for s in sents]
        res = self.model.translate_batch(
            batch, target_prefix=[[LANGUAGES[tgt]["nllb"]]] * len(batch),
            beam_size=4, max_decoding_length=256, repetition_penalty=1.1)
        out = []
        for r in res:
            hyp = r.hypotheses[0]
            if hyp and hyp[0] == LANGUAGES[tgt]["nllb"]:
                hyp = hyp[1:]
            out.append(self._decode(hyp))
        return tidy(" ".join(o for o in out if o))

    def translate_all(self, text: str, src: str, targets: list[str]) -> dict[str, str]:
        result = {}
        for t in targets:
            if t == src or t not in LANGUAGES:
                continue
            try:
                result[t] = self.translate(text, src, t)
            except Exception as e:  # keep the meeting running
                log.exception("translation %s->%s failed", src, t)
                result[t] = f"[translation error: {e}]"
        return result
