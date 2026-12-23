"""Settings and folder locations.

Everything lives under %LOCALAPPDATA%\\MeetingAssistant on Windows
(or ~/.meeting_assistant elsewhere) unless MEETING_ASSISTANT_HOME is set.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


def app_home() -> Path:
    env = os.environ.get("MEETING_ASSISTANT_HOME")
    if env:
        base = Path(env)
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "MeetingAssistant"
    else:
        base = Path.home() / ".meeting_assistant"
    base.mkdir(parents=True, exist_ok=True)
    return base


def models_dir() -> Path:
    d = app_home() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


# Language codes used across the app (ISO 639-1) and their NLLB codes.
LANGUAGES = {
    # Speech is read as Najdi/Saudi Arabic (ars_Arab), which handles Gulf dialect better;
    # translations into Arabic are written in Modern Standard Arabic (arb_Arab).
    "ar": {"name": "Arabic", "nllb": "arb_Arab", "nllb_src": "ars_Arab", "rtl": True},
    "en": {"name": "English", "nllb": "eng_Latn", "rtl": False},
    "ur": {"name": "Urdu", "nllb": "urd_Arab", "rtl": True},
}


@dataclass
class Settings:
    # Speech recognition
    whisper_model: str = "large-v3"   # best Arabic accuracy; "large-v3-turbo" is faster
    device: str = "auto"                    # auto | cuda | cpu
    spoken_languages: list[str] = field(default_factory=lambda: ["ar", "en"])
    beam_size: int = 5
    # Translation
    translate_to: list[str] = field(default_factory=lambda: ["en", "ur"])
    translation_model: str = "nllb-200-distilled-1.3B-ct2-int8"
    # Audio
    audio_source: str = "both"              # mic | teams | system | both
    mic_device: str = ""                    # empty = Windows default
    speaker_device: str = ""                # empty = Windows default output (loopback)
    vad_threshold: float = 0.5
    min_silence_s: float = 0.6
    max_segment_s: float = 15.0
    # Speakers
    expected_speakers: int = 0              # 0 = detect automatically
    speaker_threshold: float = 0.35         # live: voice similarity to join an existing speaker
    regroup_threshold: float = 0.30         # after the meeting: similarity to keep lines together
    voice_match_threshold: float = 0.62     # similarity to auto-name a known voice
    my_name: str = ""                       # the app's user; also the name of their voiceprint
    my_other_names: str = ""                # how people address them, e.g. "Ali, علي" (comma separated)
    # Recording
    save_audio: bool = True                 # keep the encrypted sound of each meeting
    # Minutes
    ollama_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3:8b"
    minutes_language: str = "en"            # en | ar | ur
    # Subtitles
    subtitle_language: str = "en"
    subtitle_font_size: int = 26
    subtitle_opacity: float = 0.80
    # Conversation (two-way voice translation)
    conv_hear: str = "en"                   # language I hear: en | ur
    conv_mic: str = ""                      # empty = Windows default
    conv_my_output: str = ""                # where I hear the translation
    conv_their_output: str = ""             # where the other person hears Arabic
    conv_my_voice: str = "female"           # female | male (Urdu has one male voice)
    conv_their_voice: str = "male"
    conv_pause_mic: bool = True             # ignore the microphone while a translation plays
    conv_silence_s: float = 0.5             # pause that ends a sentence
    conv_save: bool = True                  # keep the text in History
    # Outlook calendar (classic Outlook desktop app)
    use_outlook: bool = True
    # Updates
    update_repo: str = "honeysep89/meeting-assistant"  # GitHub repository that publishes releases
    check_updates: bool = True
    skipped_version: str = ""
    settings_version: int = 2

    @classmethod
    def path(cls) -> Path:
        return app_home() / "settings.json"

    @classmethod
    def load(cls) -> "Settings":
        p = cls.path()
        s = cls()
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                for k, v in data.items():
                    if hasattr(s, k):
                        setattr(s, k, v)
                if data.get("settings_version", 1) < 2:
                    # 0.1 split one person into many speakers; use the tuned default
                    if data.get("speaker_threshold", 0.55) >= 0.5:
                        s.speaker_threshold = cls.speaker_threshold
                    s.settings_version = 2
                if not str(s.update_repo or "").strip():
                    s.update_repo = cls.update_repo  # the first 0.2.0 saved a blank here: updates never came
            except (OSError, ValueError):
                pass
        return s

    def save(self) -> None:
        self.path().write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
