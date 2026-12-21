# Publishing a new version

The app updates itself from **GitHub Releases**. A release is a version number, release
notes and two files: `MeetingAssistant-<version>.zip` and `MeetingAssistant-<version>.zip.sha256`.

## One-time setup

1. Create a free GitHub account at <https://github.com/signup>.
2. Create a repository: <https://github.com/new>
   - Name: `meeting-assistant`
   - Visibility: **Public**. The app downloads updates without a password, which only works
     for public repositories. The repository holds program code only. Your meetings, voices and
     settings never leave your PC.
   - Leave everything else as is, and press **Create repository**.
3. Connect GitHub to Claude: <https://claude.ai/connect-github>, then install the Claude GitHub App
   on the new repository: <https://github.com/apps/claude/installations/select_target>.
4. Tell Claude the repository name (e.g. `yourname/meeting-assistant`) and add it to the Claude
   project. Claude uploads the code; the workflow in `.github/workflows/release.yml` comes with it.
5. In the app: Settings → Updates → GitHub repository = `yourname/meeting-assistant`, then
   **Save settings**.

## Each release

1. Make the changes, set `__version__` in `meeting_assistant/__init__.py` (e.g. `0.3.0`) and add a
   `## [0.3.0] - date` section at the top of `CHANGELOG.md`.
2. Commit and push to `main`.
3. GitHub Actions sees a version that has no release yet, runs the tests, builds the zip and
   checksum with `tools/make_release.py`, and publishes release `v0.3.0` with the changelog
   section as notes. Pushes that keep the same version publish nothing.
4. Every installed app finds it on its next daily check, or when you press **Check for updates now**.

Optional: put an `update.json` file with `{"download_models": true}` in the repository when a
version needs new model files. The installer then runs the model download after updating.

Manual alternative: run `python tools/make_release.py` and upload the two files from `dist/` to a
new release on GitHub with tag `v<version>`. You can also re-run the workflow from the repository's
Actions tab ("release" → Run workflow).
