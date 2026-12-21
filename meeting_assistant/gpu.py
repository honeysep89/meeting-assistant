"""Make NVIDIA CUDA/cuDNN DLLs from pip wheels visible on Windows, and pick a device."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_done = False


def register_cuda_dlls() -> None:
    """faster-whisper/CTranslate2 need cuBLAS 12 and cuDNN 9. setup.bat installs them as
    pip wheels (nvidia-cublas-cu12, nvidia-cudnn-cu12); their DLL folders must be on the
    DLL search path before ctranslate2 loads."""
    global _done
    if _done or os.name != "nt":
        return
    _done = True
    for base in map(Path, sys.path):
        nv = base / "nvidia"
        if not nv.is_dir():
            continue
        for bin_dir in nv.glob("*/bin"):
            try:
                os.add_dll_directory(str(bin_dir))
            except OSError:
                pass
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def cuda_available() -> bool:
    register_cuda_dlls()
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def pick_device(pref: str) -> str:
    if pref == "cpu":
        return "cpu"
    if pref == "cuda":
        return "cuda"
    return "cuda" if cuda_available() else "cpu"
