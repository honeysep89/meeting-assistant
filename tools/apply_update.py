"""Installs a downloaded update. Started by the app (meeting_assistant/updater.py), which then quits.

Standard library only, because it replaces the app's own files. Steps:
wait for the app to exit -> back up program files -> copy the new files -> update Python
packages if requirements.txt changed -> start the app again. On any failure the backup
is restored. Your data folder (meetings, settings, voices, models) is never touched.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SKIP = {".venv", ".git", "__pycache__", ".pytest_cache", "dist"}
NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def log(home: Path, msg: str) -> None:
    (home / "logs").mkdir(parents=True, exist_ok=True)
    with open(home / "logs" / "update.log", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def wait_for_exit(pid: int, timeout: float = 120) -> None:
    if os.name == "nt":
        import ctypes
        SYNCHRONIZE = 0x00100000
        h = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, pid)
        if h:
            ctypes.windll.kernel32.WaitForSingleObject(h, int(timeout * 1000))
            ctypes.windll.kernel32.CloseHandle(h)
        time.sleep(1.0)  # let Windows release file handles
        return
    end = time.time() + timeout
    while time.time() < end:
        try:
            os.kill(pid, 0)
        except OSError:
            return
        time.sleep(0.3)


def program_files(root: Path):
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if any(part in SKIP for part in rel.parts) or p.suffix == ".pyc":
            continue
        if p.is_file():
            yield rel


def copy_tree(src: Path, dst: Path) -> None:
    for rel in program_files(src):
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(10):  # a file may still be locked for a moment
            try:
                shutil.copy2(src / rel, target)
                break
            except PermissionError:
                time.sleep(0.5)
        else:
            raise PermissionError(f"{target} is in use")


def remove_stale(src: Path, dst: Path) -> None:
    """Delete package files that the new version no longer has (old modules)."""
    new = set(program_files(src))
    for rel in list(program_files(dst)):
        if rel.parts[0] in ("meeting_assistant", "tools", "tests") and rel not in new:
            (dst / rel).unlink(missing_ok=True)


def run_pip(dst: Path, home: Path) -> None:
    py = dst / ".venv" / "Scripts" / "python.exe"
    if not py.exists():
        py = Path(sys.executable)
    out = subprocess.run([str(py), "-m", "pip", "install", "--disable-pip-version-check", "-r",
                          str(dst / "requirements.txt")], capture_output=True, text=True, creationflags=NO_WINDOW)
    log(home, "pip: " + (out.stdout[-2000:] + out.stderr[-2000:]).replace("\n", " | "))
    if out.returncode != 0:
        raise RuntimeError("Installing updated Python packages failed (are you online?)")


def relaunch(dst: Path) -> None:
    py = dst / ".venv" / "Scripts" / "pythonw.exe"
    if not py.exists():
        py = Path(sys.executable)
    flags = 0x00000008 if os.name == "nt" else 0  # DETACHED_PROCESS
    subprocess.Popen([str(py), "-m", "meeting_assistant"], cwd=str(dst), creationflags=flags, close_fds=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--from-version", default="?")
    ap.add_argument("--to-version", default="?")
    ap.add_argument("--no-relaunch", action="store_true")
    a = ap.parse_args()
    src, dst, home = Path(a.src), Path(a.dst), Path(a.home)
    new_version = a.to_version
    status = {"ok": False, "from": a.from_version, "to": new_version}
    log(home, f"update {a.from_version} -> {new_version}: waiting for app (pid {a.pid})")
    wait_for_exit(a.pid)
    backup = home / "updates" / f"backup-{a.from_version}"
    try:
        if backup.exists():
            shutil.rmtree(backup)
        backup.mkdir(parents=True)
        copy_tree(dst, backup)
        old_req = (dst / "requirements.txt").read_bytes() if (dst / "requirements.txt").exists() else b""
        copy_tree(src, dst)
        remove_stale(src, dst)
        if (dst / "requirements.txt").read_bytes() != old_req:
            log(home, "requirements changed: installing packages")
            run_pip(dst, home)
        manifest = src / "update.json"
        if manifest.exists() and json.loads(manifest.read_text("utf-8")).get("download_models"):
            py = dst / ".venv" / "Scripts" / "python.exe"
            subprocess.run([str(py if py.exists() else sys.executable), "-m", "meeting_assistant.setup_models",
                            "--skip-llm"], cwd=str(dst), creationflags=NO_WINDOW, check=True)
        status["ok"] = True
        log(home, "update installed")
    except Exception as e:  # restore the previous version
        status["error"] = str(e)
        log(home, f"update failed: {e!r}; restoring backup")
        try:
            remove_stale(backup, dst)
            copy_tree(backup, dst)
        except Exception as e2:
            status["error"] += f" (restore problem: {e2})"
            log(home, f"restore failed: {e2!r}")
    (home / "updates").mkdir(parents=True, exist_ok=True)
    (home / "updates" / "status.json").write_text(json.dumps(status), encoding="utf-8")
    if not a.no_relaunch:
        relaunch(dst)
    return 0 if status["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
