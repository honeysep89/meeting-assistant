"""Follows the Microsoft Teams desktop app: its sound, its devices and its mute button.

Microsoft removed the local Teams API in 2026, so this reads what Windows shows to every program:

* which audio sessions belong to Teams, on which device, and whether they are making sound right now;
* the name of the microphone button in the Teams meeting window ("Mute mic" / "Unmute mic"), through
  UI Automation, the interface that screen readers use.

Recording only the Teams process is possible in Windows, but it delivers silence for Teams calls. The app
therefore records the device Teams plays on and lets sound through only while Teams itself is playing.

Nothing here controls Teams. When the mute button cannot be read, the microphone stays off.
"""
from __future__ import annotations

import collections
import logging
import os
import threading
import time
import unicodedata
from dataclasses import dataclass

log = logging.getLogger(__name__)

HOLD_S = 1.0            # keep listening this long after Teams goes quiet, so words are not cut
DELAY_S = 0.6           # sound waits this long, so that a mute or a first word is noticed in time
SOUND_POLL_S = 0.05
MUTE_POLL_S = 0.3
SOUND_PEAK = 0.001      # Teams is playing something
LOST_S = 3.0            # the mute button may vanish this long (Teams redraws its window)
SWITCH_S = 2.0          # quiet time before following Teams to another device

# Checked in this order: "unmute" contains "mute".
_MUTED = ("unmute", "muted", "turn on mic", "disabled", "الغاء كتم", "الغاء الكتم", "تشغيل الميكروفون",
          "غیر خاموش", "خاموشی ختم")
_LIVE = ("mute", "turn off mic", "كتم", "ايقاف الميكروفون", "خاموش")
_MIC_WORDS = ("mic", "ميكروفون", "مائیک", "مائیکروفون")


def _plain(text: str) -> str:
    """Lower case without vowel marks and hamzas, so spelling variants match."""
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")


_MUTED, _LIVE, _MIC_WORDS = (tuple(_plain(w) for w in words) for words in (_MUTED, _LIVE, _MIC_WORDS))


def is_muted(button: str) -> bool | None:
    """What the microphone button says. It names the action, so "Unmute mic" means muted."""
    name = _plain(button)
    if any(w in name for w in _MUTED):
        return True
    return False if any(w in name for w in _LIVE) else None


def is_mic_button(name: str) -> bool:
    return any(w in _plain(name) for w in _MIC_WORDS) and is_muted(name) is not None


@dataclass
class TeamsSession:
    """One Teams audio session on one device."""
    output: bool            # speaker side, else microphone side
    device_id: str
    active: bool
    peak: float = 0.0
    muted: bool = False     # in the Windows volume mixer, or the whole device


class TeamsWatcher:
    def __init__(self, sounds=None, buttons=None):
        self._open_sounds, self._open_buttons = sounds, buttons     # factories; tests pass their own
        self.speaker_id = ""        # device Teams plays on; empty until known
        self.mic_id = ""            # device Teams listens to
        self.speaker_muted = False
        self.mic_muted: bool | None = None      # None: not known
        self.in_call = False
        self._unread = ""           # text of a microphone button in an unknown language
        self._error = ""
        self._speaker_heard = 0.0
        self._listening = False     # Teams has a microphone open
        self._button_seen = 0.0
        self._sound = collections.deque(maxlen=200)     # (time, Teams is playing)
        self._mic = collections.deque(maxlen=60)        # (time, microphone is live)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        if self._open_sounds is None:
            if os.name != "nt":
                raise RuntimeError("Following Microsoft Teams works on Windows only.")
            from . import teams_windows as tw
            self._open_sounds, self._open_buttons = tw.SoundReader, tw.ButtonReader
        self._stop.clear()
        self._threads = [
            threading.Thread(target=self._loop, args=(self._open_sounds, self.sound_reading, SOUND_POLL_S),
                             daemon=True, name="teams-sound"),
            threading.Thread(target=self._loop, args=(self._open_buttons, self.button_reading, MUTE_POLL_S),
                             daemon=True, name="teams-mute")]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=2)
        self._threads = []

    def _loop(self, open_reader, handle, pause: float) -> None:
        last_error = ""
        reader = None
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                reader = reader or open_reader()
                handle(reader.read(), time.monotonic())
                if last_error:
                    last_error = self._error = ""
            except Exception as e:
                reader = None
                handle([], time.monotonic())
                if str(e) != last_error:
                    last_error = str(e)
                    log.exception("reading Teams failed")
                self._error = f"The app cannot follow Microsoft Teams: {e}"
                self._stop.wait(2.0)
            took = time.monotonic() - t0
            self._stop.wait(max(pause, took))       # never use more than half a processor core

    # ------------------------------------------------------------------ readings
    def sound_reading(self, sessions: list[TeamsSession], now: float) -> None:
        outs = [s for s in sessions if s.output and s.active]
        mics = [s for s in sessions if not s.output and s.active]
        loud = [s for s in outs if s.peak > SOUND_PEAK and not s.muted]
        with self._lock:
            here = [s for s in outs if s.device_id == self.speaker_id]
            if any(s.device_id == self.speaker_id for s in loud):
                self._speaker_heard = now
            elif loud and (not here or now - self._speaker_heard > SWITCH_S):
                self.speaker_id, self._speaker_heard = loud[0].device_id, now
            elif outs and not here:
                self.speaker_id = outs[0].device_id
            here = [s for s in outs if s.device_id == self.speaker_id]
            self.speaker_muted = bool(here) and all(s.muted for s in here)
            if mics and not any(s.device_id == self.mic_id for s in mics):
                self.mic_id = mics[0].device_id
            self._listening = bool(mics)
            self._sound.append((now, any(s.device_id == self.speaker_id for s in loud)))

    def button_reading(self, names: list[str], now: float) -> None:
        states = [is_muted(n) for n in names]
        with self._lock:
            unread = names[states.index(None)] if None in states and set(states) == {None} else ""
            if unread and unread != self._unread:
                log.warning("unknown Teams microphone button: %s", unread)
            self._unread = unread
            if False in states or True in states:
                muted: bool | None = False not in states    # two meetings: the live one counts
                self._button_seen = now
            elif not names and self._listening and now - self._button_seen < LOST_S:
                muted = self.mic_muted
            else:
                muted = None
            if muted != self.mic_muted:
                log.info("Teams microphone: %s", {True: "muted", False: "live", None: "unknown"}[muted])
            self.mic_muted = muted
            self.in_call = bool(names) or self._listening
            self._mic.append((now, muted is False))

    # ------------------------------------------------------------------ decisions
    def hears_mic(self, t: float) -> bool:
        """Was the Teams microphone live at time ``t``? Uses the first reading after it."""
        with self._lock:
            return next((live for at, live in self._mic if at >= t), bool(self._mic) and self._mic[-1][1])

    def hears_sound(self, t: float) -> bool:
        """Was Teams playing sound around time ``t``?"""
        with self._lock:
            return any(on for at, on in self._sound if at >= t - HOLD_S)

    # ------------------------------------------------------------------ words for the user
    @property
    def problem(self) -> str:
        if self._error:
            return self._error
        if self._unread:
            return (f"Teams shows “{self._unread}” on its microphone button, which the app does not know, so your "
                    "microphone is not recorded. Set the Teams language to English.")
        if not self.in_call:
            return "Waiting for a Microsoft Teams meeting. Nothing is recorded until you join one in the Teams app."
        if self.mic_muted is None:
            return ("The app cannot see the mute button of Teams, so your microphone is not recorded. "
                    "Open the Teams meeting window and do not minimise it. Other windows may cover it.")
        return ""

    @property
    def status(self) -> str:
        if not self.in_call:
            return ""
        mic = "🎤 Your microphone is on in Teams: the app hears you" if self.mic_muted is False else \
            "🔇 You are muted in Teams: the app does not hear you" if self.mic_muted else \
            "🔇 Your microphone is not recorded"
        sound = "🔇 the speaker is muted: the others are not recorded" if self.speaker_muted else \
            "🔊 only the sound of Teams is recorded"
        return f"{mic}   ·   {sound}"
