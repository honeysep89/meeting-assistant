"""Finds and installs Python packages that requirements.txt asks for but this PC does not have."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement

log = logging.getLogger(__name__)

REQUIREMENTS = Path(__file__).resolve().parent.parent / "requirements.txt"


def missing(path: Path = REQUIREMENTS) -> list[str]:
    """Names of required packages that are absent or have the wrong version."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text("utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        req = Requirement(line)
        if req.marker and not req.marker.evaluate():
            continue
        try:
            if not req.specifier.contains(metadata.version(req.name), prereleases=True):
                out.append(req.name)
        except metadata.PackageNotFoundError:
            out.append(req.name)
    return out


def install(path: Path = REQUIREMENTS) -> None:
    py = Path(sys.executable).with_name("python.exe") if os.name == "nt" else Path(sys.executable)
    r = subprocess.run([str(py), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(path)],
                       capture_output=True, text=True, creationflags=0x08000000 if os.name == "nt" else 0)
    log.info("pip: %s", (r.stdout[-1500:] + r.stderr[-1500:]).replace("\n", " | "))
    if r.returncode != 0:
        raise RuntimeError("Is the PC online? " + (r.stderr.strip().splitlines() or [""])[-1])
