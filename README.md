# Meeting Assistant (offline, Arabic / English)

A private meeting assistant for Windows 10/11. It listens to physical meetings or Teams/Zoom
calls, writes a live transcript of Saudi/Gulf Arabic and English, translates Arabic into
English and Urdu as people speak, shows silent subtitles, tells speakers apart, and writes
the minutes (summary, decisions, action items with owners and deadlines) with a local AI.
Everything runs on your laptop. After the one-time setup no internet is needed and
nothing leaves the PC.

## Install (once, with internet, about 20–40 minutes)

1. Install **Python 3.12** from <https://www.python.org/downloads/windows/> and tick
   **"Add python.exe to PATH"**.
2. Make sure the NVIDIA driver is up to date (GeForce Experience / NVIDIA App).
3. Unzip this folder somewhere permanent, e.g. `C:\MeetingAssistant`.
4. Double-click **`setup.bat`**. It installs the libraries, downloads the speech,
   translation and speaker models (~5 GB), offers to install **Ollama** (free local AI
   runtime) and downloads the minutes model `qwen3:8b` (~5 GB). It also puts a
   **Meeting Assistant** shortcut on your desktop.

Start the app with the desktop shortcut or `run.bat`. (`run-debug.bat` shows a console
with errors, useful if something goes wrong.)

## Using it

**Live meeting tab**
- Choose the source:
  - *Physical meeting (microphone)* for a meeting room.
  - *Microsoft Teams only (follows the Teams mute button)* for calls in the Teams desktop app. Your microphone is
    recorded only while you are unmuted in Teams, and computer sound only while Teams is playing. The line under the
    buttons shows what the app hears. Keep the meeting window open (it may be covered, not minimised).
  - *Teams / Zoom (computer audio + my microphone)* captures the other participants from
    the PC's audio and you from the microphone. Use a headset so the microphone does not
    pick up the speakers a second time.
- Press **Start meeting**. Each sentence appears with the speaker, the original text and the
  translations. Press **Subtitles** for a floating always-on-top caption bar (drag to
  move, corner to resize) that you can put over Teams/Zoom.
- Set **People** to the number of people in the meeting if you know it (or leave **Auto**).
  The app never creates more speakers than that.
- Speakers are detected and counted automatically ("Speaker 1", "Speaker 2"…). Select one and
  press **▶ Play** to hear a few seconds of their voice, double-click to rename, **Merge…** if one
  person was split in two, and **Remember voice** so that person is named automatically next time.
- When the meeting stops, all voices are grouped again using the whole meeting, and tiny
  "speakers" with one or two short lines are merged into the closest real speaker. Names you
  gave are kept.
- **📅 Calendar** lists today's meetings from classic Outlook (no sign-in, offline). Pick one to use
  its title and invite list; with the title left empty, the meeting on right now is used
  automatically. Invited people are offered as names when you rename a speaker.
- Type your own notes on the right; they are given to the AI with the transcript.
- Press **Stop meeting**. The minutes are written automatically (1–3 minutes).

**Conversation tab** (two-way voice translation, face to face)
- Press **Start conversation** and talk normally, one person at a time. Your Urdu or English is spoken in Arabic;
  the other person's Arabic is spoken to you in the language chosen in **I want to hear**.
- Pause briefly after each sentence or two. The translation starts after the pause. The status bar shows how long it took.
- **Who is talking**: leave on **Auto**. If the app picks the wrong language, press **Me** or **Other person**.
- Choose the microphone and where each person hears the translation at the bottom of the tab.
- Keep **Pause the microphone while a translation plays** on when you use loudspeakers. While it is on, wait for the
  translation to finish before you talk. Turn it off only with headphones or an echo-cancelling speakerphone.

**Recordings tab** (the sound of your meetings)
- Every meeting is recorded, encrypted, on this PC. Pick one to listen to it; **Reduce background noise** removes fans and
  air conditioning while you listen.
- **Analyze** goes through the recording again, offline: it finds the moments where the speaker changes, counts the people,
  recognises you and the voices you saved, writes the text and translation, and then a summary with the tasks of each
  person. Set **People** if you know how many spoke. Tick **Remove noise first** only for
  recordings with loud steady noise. The result is kept apart from the live transcript in History.
- **Save audio…** writes a normal WAV file (not encrypted). **Delete audio** removes the recording and its analysis.
- Tell the people in the meeting that it is being recorded.

**My voice**: press the green line on the Live tab (or Settings → Speakers → *My name and voice*), type your name and talk
for 20 seconds. Your lines are then marked **(me)**, and the minutes start with **My tasks**.

**History tab**: search every meeting in Arabic, English or Urdu, open a meeting, regenerate
the minutes, and **Export Word / PDF / Excel**. **Speakers…** lets you play, rename, merge or
remember a speaker, or **Re-group all speakers** with a number of people. The Excel file has
Summary, Action items (with a Status column), Decisions and Transcript sheets.

**Settings tab**: press **↻ Refresh devices** after connecting a Bluetooth headset (the
lists also refresh each time you open Settings). If the chosen device is not connected when a meeting
starts, the app uses the Windows default one and shows an orange warning. Model choices, languages, subtitle language and size, audio devices,
speaker sensitivity, minutes language (English, Arabic or Urdu), and your own technical
vocabulary: extra terms, plus corrections such as `فورتي جيت = FortiGate`.

## Updates

Settings → Updates: enter the GitHub repository that publishes the releases (for example
`yourname/meeting-assistant`) and press **Check for updates now**. With "check when the
app opens" on, the app looks for a new version at start-up when you are online and asks before installing.
Installing downloads the new version, checks its SHA-256 checksum, closes the app, replaces the
program files (keeping a backup), updates Python packages if needed and opens the app again.
Meetings, settings, voices and AI models are never touched. If something fails, the previous
version is restored. See [RELEASING.md](RELEASING.md) for how new versions are published.

## How it works

| Part | Model / library | Runs on |
|---|---|---|
| Speech recognition (Arabic + English) | Whisper large-v3 via faster-whisper | GPU (CPU fallback) |
| Translation Arabic ⇄ English, → Urdu | Meta NLLB-200 1.3B (CTranslate2 int8), Saudi-Arabic input | GPU |
| Voice activity | Silero VAD (sherpa-onnx) | CPU |
| Speaker detection / voice recognition | CAM++ speaker embeddings (sherpa-onnx) | CPU |
| Recording analysis | pyannote segmentation 3.0 (speaker changes), GTCRN (noise reduction while listening) | CPU |
| Spoken translation | Supertonic 3 (Arabic, English) and Piper "fasih" (Urdu) via sherpa-onnx | CPU |
| Minutes | Qwen3 8B via Ollama | GPU |
| Storage | SQLite + FTS5 search, AES-256-GCM encrypted, key protected by Windows DPAPI | – |

- On an RTX 4060-class 8 GB GPU, Whisper (~3 GB) and NLLB (~1.5 GB) stay loaded during
  the meeting. They are released before the minutes are written, so Qwen3 8B gets the GPU.
- If live text lags, choose `large-v3-turbo` in Settings (faster, slightly less accurate in
  Arabic). Then run `.venv\Scripts\python -m meeting_assistant.setup_models --whisper large-v3-turbo`
  once with internet.
- Data lives in `%LOCALAPPDATA%\MeetingAssistant`: `meetings.db.enc` (encrypted history),
  `key.bin` (DPAPI-protected key: only your Windows account on this PC can open it),
  `models\`, `settings.json`, `vocabulary.json`, `logs\`. Back up `meetings.db.enc`
  **and** `key.bin` together. The backup can only be opened by the same Windows user.
- `recordings\` holds the audio of each meeting, encrypted with the same key (about 60 MB an hour). Turn it off in Settings
  → Audio devices. With it off, only the text and a 6-second voice sample per speaker are kept.

## Limits

- *Microsoft Teams only* reads the name of the mute button in the Teams window, because Microsoft removed the interface
  for other programs in 2026. A change in Teams can break this; the app then keeps your microphone off and shows a
  warning. Set Teams to English: Arabic button names are supported but untested. Teams in a browser does not work.
- While you are unmuted, other voices near your microphone are still heard. If a video plays at the same moment as
  someone speaks in Teams, both are recorded.
- Accuracy on Gulf dialect is good for clear speech and weaker for fast, overlapping or
  very colloquial speech. Translation is sentence-by-sentence machine translation.
- Speaker separation works per sentence. Two people talking at once become one line.
- Conversation mode translates after each pause, not word by word. Arabic is spoken in Modern Standard Arabic, not Gulf
  dialect. Urdu speech is recognised less accurately than Arabic and English, and Urdu has one male voice.
- Do not rely on it alone for medical, legal or financial matters: machine translation makes mistakes.
- NLLB-200 is licensed CC-BY-NC 4.0 (fine for personal use, not for selling the app).

## Development

```
pip install -r requirements.txt -r requirements-dev.txt
pytest                       # fast tests
MA_TEST_MODELS=<models dir> pytest tests/test_real_models.py   # with real models
```
