"""Online updates from GitHub Releases.

How it works:
1. ``check()`` asks GitHub for the latest release of the configured repository
   (Settings → Updates). A release is newer when its tag (e.g. v0.3.0) is above
   the running version.
2. ``download()`` fetches the release zip and its .sha256 file and verifies the checksum.
3. ``stage()`` unpacks it into %LOCALAPPDATA%\\MeetingAssistant\\updates\\<version>.
4. ``launch_installer()`` starts ``tools/apply_update.py`` from the new version and the app
   closes. The installer waits for the app to exit, backs up the current program files,
   copies the new ones, updates Python packages if requirements.txt changed, and starts
   the app again. If anything fails it restores the backup.

Your meetings, settings, voices and AI models live in %LOCALAPPDATA%\\MeetingAssistant
and are never touched by an update.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests

from . import __version__
from .config import app_home

log = logging.getLogger(__name__)

API = "https://api.github.com/repos/{repo}/releases/latest"
ALLOWED_DOWNLOAD_HOSTS = ("https://github.com/", "https://objects.githubusercontent.com/",
                          "https://release-assets.githubusercontent.com/")


class UpdateError(RuntimeError):
    pass


@dataclass
class ReleaseInfo:
    version: str
    notes: str
    zip_url: str
    sha256_url: str
    size: int
    page_url: str


def parse_version(v: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", v.split("-")[0].split("+")[0])
    return tuple(int(n) for n in nums[:3]) + (0,) * (3 - len(nums[:3]))


def is_newer(candidate: str, current: str = __version__) -> bool:
    return parse_version(candidate) > parse_version(current)


def install_dir() -> Path:
    """Folder that holds setup.bat, run.bat, .venv and the meeting_assistant package."""
    return Path(__file__).resolve().parent.parent


def updates_dir() -> Path:
    d = app_home() / "updates"
    d.mkdir(parents=True, exist_ok=True)
    return d


def check(repo: str, current: str = __version__, timeout: float = 8.0) -> ReleaseInfo | None:
    """Return the latest release if it is newer than ``current``; None if up to date."""
    repo = repo.strip().strip("/")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise UpdateError("Set the update repository in Settings as owner/name, e.g. myname/meeting-assistant.")
    try:
        r = requests.get(API.format(repo=repo), timeout=timeout,
                         headers={"Accept": "application/vnd.github+json", "User-Agent": "MeetingAssistant-updater"})
    except requests.RequestException as e:
        raise UpdateError(f"Could not reach GitHub (are you online?): {e}") from e
    if r.status_code == 404:
        raise UpdateError(f"No published release found for {repo}. Check the repository name, and that it is public.")
    if r.status_code != 200:
        raise UpdateError(f"GitHub answered {r.status_code}: {r.text[:200]}")
    rel = r.json()
    version = rel.get("tag_name", "").lstrip("vV")
    if not version or not is_newer(version, current):
        return None
    assets = {a["name"]: a for a in rel.get("assets", [])}
    zip_asset = next((a for n, a in assets.items() if n.lower().endswith(".zip")), None)
    if not zip_asset:
        raise UpdateError(f"Release {version} has no .zip file attached.")
    sha_asset = assets.get(zip_asset["name"] + ".sha256")
    if not sha_asset:
        raise UpdateError(f"Release {version} has no {zip_asset['name']}.sha256 checksum file.")
    return ReleaseInfo(version=version, notes=rel.get("body") or "", zip_url=zip_asset["browser_download_url"],
                       sha256_url=sha_asset["browser_download_url"], size=int(zip_asset.get("size", 0)),
                       page_url=rel.get("html_url", ""))


def _get(url: str, **kw) -> requests.Response:
    if not url.startswith(ALLOWED_DOWNLOAD_HOSTS):
        raise UpdateError(f"Refusing to download from {url}")
    r = requests.get(url, timeout=30, headers={"User-Agent": "MeetingAssistant-updater"}, **kw)
    if not r.url.startswith(ALLOWED_DOWNLOAD_HOSTS):
        raise UpdateError(f"Download was redirected to an unexpected site: {r.url}")
    r.raise_for_status()
    return r


def download(info: ReleaseInfo, progress=lambda done, total: None, cancelled=lambda: False) -> Path:
    expected = _get(info.sha256_url).text.split()[0].strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise UpdateError("The checksum file is not valid.")
    dest = updates_dir() / f"MeetingAssistant-{info.version}.zip"
    part = dest.with_suffix(".part")
    h = hashlib.sha256()
    done = 0
    with _get(info.zip_url, stream=True) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or info.size or 0)
        for chunk in r.iter_content(chunk_size=256 * 1024):
            if cancelled():
                f.close()
                part.unlink(missing_ok=True)
                raise UpdateError("Download cancelled.")
            f.write(chunk)
            h.update(chunk)
            done += len(chunk)
            progress(done, total)
    if h.hexdigest() != expected:
        part.unlink(missing_ok=True)
        raise UpdateError("The download is damaged (checksum mismatch). Please try again.")
    os.replace(part, dest)
    return dest


def stage(zip_path: Path, version: str) -> Path:
    """Unpack the release and return the folder that contains meeting_assistant/."""
    target = updates_dir() / version
    if target.exists():
        shutil.rmtree(target)
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():  # no absolute paths or ../ tricks
            if name.startswith(("/", "\\")) or ".." in Path(name).parts:
                raise UpdateError("The update archive contains unsafe paths.")
        z.extractall(target)
    roots = [p.parent.parent for p in target.rglob("meeting_assistant/__init__.py")]
    if not roots:
        raise UpdateError("The update archive does not contain the app.")
    root = min(roots, key=lambda p: len(p.parts))
    m = re.search(r'__version__\s*=\s*"([^"]+)"', (root / "meeting_assistant" / "__init__.py").read_text("utf-8"))
    if not m or parse_version(m.group(1)) != parse_version(version):
        raise UpdateError("The update archive's version does not match the release.")
    if not (root / "tools" / "apply_update.py").exists():
        raise UpdateError("The update archive has no installer.")
    return root


def launch_installer(staged: Path, version: str, dest: Path | None = None) -> None:
    """Start the installer in the background; the caller must then quit the app."""
    dest = dest or install_dir()
    venv = dest / ".venv" / "Scripts"
    py = venv / "pythonw.exe" if (venv / "pythonw.exe").exists() else Path(sys.executable)
    args = [str(py), str(staged / "tools" / "apply_update.py"), "--pid", str(os.getpid()),
            "--src", str(staged), "--dst", str(dest), "--home", str(app_home()), "--from-version", __version__,
            "--to-version", version]
    flags = 0
    if os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    log.info("starting installer: %s", args)
    subprocess.Popen(args, cwd=str(staged), creationflags=flags, close_fds=True)


def can_self_update() -> tuple[bool, str]:
    d = install_dir()
    if not (d / ".venv").is_dir():
        return False, f"Automatic install needs the app installed with setup.bat (no .venv in {d})."
    if (d / ".git").exists():
        return False, "This is a development copy (git). Update it with git instead."
    return True, ""


def pop_update_result() -> dict | None:
    """Result left by the installer for the app to show once after restarting."""
    p = updates_dir() / "status.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text("utf-8"))
    except (OSError, ValueError):
        data = None
    p.unlink(missing_ok=True)
    return data


def changelog_section(version: str, root: Path | None = None) -> str:
    """The CHANGELOG.md entry for a version (shown as "What's new")."""
    p = (root or install_dir()) / "CHANGELOG.md"
    if not p.exists():
        return ""
    text = p.read_text("utf-8")
    m = re.search(rf"^## \[?v?{re.escape(version)}\]?.*?$(.*?)(?=^## |\Z)", text, re.S | re.M)
    return m.group(1).strip() if m else ""
