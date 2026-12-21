import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

# Folder with silero_vad.onnx and the CAM++ speaker model (setup_models downloads them).
TEST_MODELS = Path(os.environ.get("MA_TEST_MODELS", Path.home() / "models"))


@pytest.fixture(autouse=True)
def app_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MEETING_ASSISTANT_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def models(app_home):
    md = app_home / "models"
    md.mkdir(parents=True, exist_ok=True)
    for f in TEST_MODELS.glob("*.onnx"):
        os.symlink(f, md / f.name)
    return md


def have_models():
    return (TEST_MODELS / "silero_vad.onnx").exists() and \
        (TEST_MODELS / "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx").exists()


def tts(text: str, voice: str, speed: int = 150, pitch: int = 50) -> np.ndarray:
    """16 kHz mono float32 speech from espeak-ng (test helper)."""
    if not shutil.which("espeak-ng"):
        pytest.skip("espeak-ng not installed")
    wav = subprocess.run(["espeak-ng", "-v", voice, "-s", str(speed), "-p", str(pitch), "--stdout", text],
                         capture_output=True, check=True).stdout
    pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ar", "16000", "-ac", "1",
                          "-f", "s16le", "pipe:1"], input=wav, capture_output=True, check=True).stdout
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
