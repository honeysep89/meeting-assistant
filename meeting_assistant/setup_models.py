"""One-time model download (needs internet). After this the app works fully offline.

    python -m meeting_assistant.setup_models            # default models
    python -m meeting_assistant.setup_models --whisper large-v3-turbo
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from .config import Settings, models_dir
from .speakers import EMBED_MODEL
from .pipeline import VAD_MODEL
from .voice import download_voices

GITHUB = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
FILES = {
    VAD_MODEL: f"{GITHUB}/asr-models/silero_vad.onnx",
    EMBED_MODEL: f"{GITHUB}/speaker-recongition-models/{EMBED_MODEL}",
}
NLLB_REPO = "OpenNMT/nllb-200-distilled-1.3B-ct2-int8"


def _download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  ✓ {dest.name} already present")
        return
    print(f"  ↓ {dest.name}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--whisper", default=None, help="large-v3 (default), large-v3-turbo, medium…")
    ap.add_argument("--llm", default=None, help="Ollama model for minutes (default qwen3:8b)")
    ap.add_argument("--skip-llm", action="store_true")
    a = ap.parse_args()

    s = Settings.load()
    if a.whisper:
        s.whisper_model = a.whisper
    if a.llm:
        s.llm_model = a.llm
    s.save()
    md = models_dir()
    print(f"Models folder: {md}\n")

    print("[1/5] Voice activity + speaker fingerprint models")
    for name, url in FILES.items():
        _download(url, md / name)

    print(f"[2/5] Whisper speech recognition ({s.whisper_model}) – about 1.5–3 GB")
    from faster_whisper import download_model
    wdir = md / f"whisper-{s.whisper_model}"
    download_model(s.whisper_model, output_dir=str(wdir))
    print("  ✓ done")

    print("[3/5] NLLB-200 translation (Arabic/English/Urdu) – about 1.4 GB")
    from huggingface_hub import snapshot_download
    snapshot_download(NLLB_REPO, local_dir=str(md / s.translation_model))
    print("  ✓ done")

    print(f"[4/5] Local AI model for meeting minutes ({s.llm_model}) via Ollama")
    if a.skip_llm:
        print("  skipped")
    elif shutil.which("ollama"):
        subprocess.call(["ollama", "pull", s.llm_model])
    else:
        print("  Ollama is not installed. Install it free from https://ollama.com/download ,\n"
              f"  then run:  ollama pull {s.llm_model}")
    print("[5/5] Voices for spoken translation (Arabic, English, Urdu) – about 200 MB")
    download_voices(lambda m: print(f"  {m}"))
    print("  ✓ done")
    print("\nSetup complete. The app now runs offline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
