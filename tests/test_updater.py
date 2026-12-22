import hashlib
import json
import shutil
import subprocess
import sys
import threading
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from meeting_assistant import __version__, updater

ROOT = Path(__file__).resolve().parent.parent


def test_versions():
    assert updater.is_newer("0.10.0", "0.9.9") and not updater.is_newer("v0.2.0", "0.2.0")
    assert updater.parse_version("v1.2") == (1, 2, 0)


def _release_zip(tmp: Path, version: str, extra_req: str = "") -> Path:
    """A release archive of the current source tree, relabelled as ``version``."""
    src = tmp / "src"
    shutil.copytree(ROOT, src, ignore=shutil.ignore_patterns(".venv", "__pycache__", ".pytest_cache", "dist", ".git"))
    init = src / "meeting_assistant" / "__init__.py"
    init.write_text(init.read_text().replace(f'"{__version__}"', f'"{version}"'))
    (src / "meeting_assistant" / "new_module.py").write_text("X = 1\n")
    if extra_req:
        (src / "requirements.txt").write_text(extra_req)
    cl = src / "CHANGELOG.md"
    cl.write_text(cl.read_text().replace("# Changelog\n", f"# Changelog\n\n## [{version}] - 2027-01-01\n- Better.\n"))
    out = subprocess.run([sys.executable, str(src / "tools" / "make_release.py"), f"v{version}"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    return src / "dist" / f"MeetingAssistant-{version}.zip"


@pytest.fixture
def fake_github(tmp_path, monkeypatch):
    """Serves /repos/o/r/releases/latest and the release files from a local web server."""
    web = tmp_path / "web"
    web.mkdir()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(web)))
    srv.RequestHandlerClass.log_message = lambda *a: None
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}/"
    monkeypatch.setattr(updater, "API", base + "repos/{repo}/releases/latest.json")
    monkeypatch.setattr(updater, "ALLOWED_DOWNLOAD_HOSTS", (base,))

    def publish(zip_path: Path, version: str, corrupt=False):
        shutil.copy(zip_path, web / zip_path.name)
        digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        if corrupt:
            digest = "0" * 64
        (web / (zip_path.name + ".sha256")).write_text(f"{digest}  {zip_path.name}\n")
        api = web / "repos" / "o" / "r" / "releases"
        api.mkdir(parents=True, exist_ok=True)
        (api / "latest.json").write_text(json.dumps({
            "tag_name": f"v{version}", "body": "- Better.", "html_url": base,
            "assets": [{"name": zip_path.name, "browser_download_url": base + zip_path.name,
                        "size": zip_path.stat().st_size},
                       {"name": zip_path.name + ".sha256", "browser_download_url": base + zip_path.name + ".sha256"}]}))
    yield publish
    srv.shutdown()


def _installed_copy(tmp: Path) -> Path:
    dst = tmp / "installed"
    shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".venv", "__pycache__", ".pytest_cache", "dist", ".git"))
    (dst / ".venv").mkdir()
    (dst / ".venv" / "keep.txt").write_text("venv must survive")
    (dst / "meeting_assistant" / "obsolete.py").write_text("old\n")
    return dst


def _run_installer(staged: Path, dst: Path, home: Path, version: str):
    done = subprocess.run([sys.executable, "-c", "pass"])  # a pid that has already exited
    return subprocess.run([sys.executable, str(staged / "tools" / "apply_update.py"), "--pid", "999999",
                           "--src", str(staged), "--dst", str(dst), "--home", str(home),
                           "--from-version", __version__, "--to-version", version, "--no-relaunch"],
                          capture_output=True, text=True, timeout=300), done


def test_check_download_stage_install(tmp_path, fake_github, app_home):
    z = _release_zip(tmp_path, "9.0.0")
    fake_github(z, "9.0.0")
    info = updater.check("o/r")
    assert info.version == "9.0.0" and info.notes == "- Better."
    seen = []
    path = updater.download(info, progress=lambda d, t: seen.append((d, t)))
    assert path.exists() and seen[-1][0] == seen[-1][1]
    staged = updater.stage(path, info.version)
    assert (staged / "meeting_assistant" / "new_module.py").exists()

    dst = _installed_copy(tmp_path)
    out, _ = _run_installer(staged, dst, app_home, "9.0.0")
    assert out.returncode == 0, out.stderr
    assert '"9.0.0"' in (dst / "meeting_assistant" / "__init__.py").read_text()
    assert (dst / "meeting_assistant" / "new_module.py").exists()
    assert not (dst / "meeting_assistant" / "obsolete.py").exists()
    assert (dst / ".venv" / "keep.txt").read_text() == "venv must survive"
    assert (app_home / "updates" / f"backup-{__version__}" / "meeting_assistant" / "obsolete.py").exists()
    res = updater.pop_update_result()
    assert res == {"ok": True, "from": __version__, "to": "9.0.0"} and updater.pop_update_result() is None
    assert "Better" in updater.changelog_section("9.0.0", dst)


def test_failed_install_restores_previous_version(tmp_path, fake_github, app_home):
    z = _release_zip(tmp_path, "9.1.0", extra_req="this-package-does-not-exist-xyz==1.0\n")
    staged = updater.stage(z, "9.1.0")
    dst = _installed_copy(tmp_path)
    before = (dst / "meeting_assistant" / "__init__.py").read_text()
    out, _ = _run_installer(staged, dst, app_home, "9.1.0")
    assert out.returncode == 1
    assert (dst / "meeting_assistant" / "__init__.py").read_text() == before
    assert (dst / "meeting_assistant" / "obsolete.py").exists()
    assert not (dst / "meeting_assistant" / "new_module.py").exists()
    res = updater.pop_update_result()
    assert res["ok"] is False and "packages" in res["error"]


def test_up_to_date_and_bad_checksum(tmp_path, fake_github):
    z = _release_zip(tmp_path, __version__)
    fake_github(z, __version__)
    assert updater.check("o/r") is None
    z2 = _release_zip(tmp_path / "b", "9.2.0")
    fake_github(z2, "9.2.0", corrupt=True)
    with pytest.raises(updater.UpdateError, match="checksum"):
        updater.download(updater.check("o/r"))


def test_rejects_bad_repo_and_unsafe_zip(tmp_path):
    with pytest.raises(updater.UpdateError, match="owner/name"):
        updater.check("not a repo")
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with pytest.raises(updater.UpdateError, match="unsafe"):
        updater.stage(bad, "9.9.9")


def test_blank_saved_repository_is_repaired(app_home):
    import json

    from meeting_assistant.config import Settings
    app_home.mkdir(parents=True, exist_ok=True)
    Settings.path().write_text(json.dumps({"update_repo": "", "settings_version": 2}), encoding="utf-8")
    assert Settings.load().update_repo == "honeysep89/meeting-assistant"
    Settings.path().write_text(json.dumps({"update_repo": "me/fork", "settings_version": 2}), encoding="utf-8")
    assert Settings.load().update_repo == "me/fork"
