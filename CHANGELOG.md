# Changelog

## [0.2.0] - 2026-12-21

### Speakers
- Far fewer duplicate speakers. In tests on real recordings, 4–5 people were found as about 5 speakers instead of 15–17.
- New **People** box on the Live tab: type how many people are in the meeting (or leave it on Auto).
  The app then never creates more speakers than that.
- After every meeting, all voices are grouped again using the whole meeting. Tiny "speakers" with one or two
  short lines are merged into the closest real speaker. Names you gave are kept.
- **Play voice**: hear a few seconds of any speaker before you rename them (Live tab, and History → Speakers…).
- **Re-group speakers** for a finished meeting, with or without a number of people (History → Speakers…).

### Audio devices
- **Refresh devices** button in Settings. The lists also refresh each time you open Settings, so Bluetooth
  headsets connected after the app started now appear.

### Updates
- The app can check for, download and install new versions from GitHub (Settings → Updates).
  Your meetings, settings, voices and models are kept. After an update, "What's new" is shown once.

## [0.1.0] - 2026-12-20
- First version: live Arabic/English transcription, translation to English and Urdu, subtitles, speaker
  detection, AI minutes with Ollama, encrypted searchable history, Word/PDF/Excel export.
