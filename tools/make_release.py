"""Build the release files for GitHub:  dist/MeetingAssistant-<version>.zip  and  .zip.sha256

    python tools/make_release.py

The zip has one top folder, MeetingAssistant/, with the program files only
(no .venv, caches or user data). Upload both files to a GitHub Release whose tag is
v<version>; the GitHub workflow in .github/workflows/release.yml does this for you.
"""
from __future__ import annotations

import hashlib
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {".venv", ".git", "__pycache__", ".pytest_cache", "dist", ".github"}


def version() -> str:
    text = (ROOT / "meeting_assistant" / "__init__.py").read_text("utf-8")
    return re.search(r'__version__\s*=\s*"([^"]+)"', text).group(1)


def main() -> int:
    v = version()
    tag = sys.argv[1] if len(sys.argv) > 1 else None
    if tag and tag.lstrip("vV") != v:
        print(f"Tag {tag} does not match __version__ {v}")
        return 1
    if f"## [{v}]" not in (ROOT / "CHANGELOG.md").read_text("utf-8"):
        print(f"CHANGELOG.md has no '## [{v}]' section")
        return 1
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    out = dist / f"MeetingAssistant-{v}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob("*")):
            rel = p.relative_to(ROOT)
            if p.is_file() and not any(part in SKIP for part in rel.parts) and p.suffix != ".pyc":
                z.write(p, Path("MeetingAssistant") / rel)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (dist / (out.name + ".sha256")).write_text(f"{digest}  {out.name}\n")
    print(out)
    print(digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
