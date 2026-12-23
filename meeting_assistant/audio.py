"""Audio capture from the microphone and from Windows system audio (WASAPI loopback).

* Physical meeting: microphone only.
* Teams / Zoom: "system" captures what the other participants say (whatever plays on
  your speakers/headset), "both" also adds your own microphone.
* Teams only: "teams" records the device Teams plays on, only while Teams is playing, and your
  microphone only while it is on in Teams (see teams.py).

Everything is converted to 16 kHz mono float32, which the speech models expect.
"""
from __future__ import annotations

import collections
import logging
import os
import queue
import threading
import time

import numpy as np

from . import teams

log = logging.getLogger(__name__)

TARGET_SR = 16000
CAPTURE_SR = 48000
BLOCK_S = 0.1
RETRY_S = 2.0           # pause before a failed device is tried again
STALL_S = 0.5           # a source that delivers nothing for this long no longer sets the pace
SILENT_S = 20.0         # a microphone without any signal for this long is reported
SILENT_PEAK = 1e-4      # a working microphone is noisier than this, even in a quiet room


def _lowpass_kernel(taps: int = 63, cutoff: float = 7600 / CAPTURE_SR) -> np.ndarray:
    n = np.arange(taps) - (taps - 1) / 2
    h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(taps)
    return (h / h.sum()).astype(np.float32)


class Resampler48to16:
    """Streaming 48 kHz -> 16 kHz (low-pass FIR then keep every 3rd sample)."""

    def __init__(self):
        self.h = _lowpass_kernel()
        self.tail = np.zeros(len(self.h) - 1, dtype=np.float32)
        self.phase = 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        buf = np.concatenate([self.tail, x.astype(np.float32)])
        y = np.convolve(buf, self.h, mode="valid")
        self.tail = buf[-(len(self.h) - 1):]
        out = y[self.phase::3]
        self.phase = (self.phase - len(y)) % 3
        return out


def _find_device(name: str, devices: list, default):
    """The device chosen in Settings, or the Windows default when it is not connected.
    Returns (device, name of the missing device or "")."""
    if not name:
        return default(), ""
    found = next((d for d in devices if d.name == name), None) or \
        next((d for d in devices if name in d.name), None)
    return (found, "") if found else (default(), name)


def play_clip(clip: np.ndarray, samplerate: int = TARGET_SR, on_error=None) -> None:
    """Play a short int16/float clip on the default output device (non-blocking)."""
    def run():
        try:
            if os.name == "nt":
                import ctypes
                ctypes.windll.ole32.CoInitializeEx(None, 0)
            import soundcard as sc
            data = clip.astype(np.float32)
            if clip.dtype == np.int16:
                data /= 32768.0
            sc.default_speaker().play(data, samplerate=samplerate)
        except Exception as e:
            log.exception("playback failed")
            if on_error:
                on_error(f"Could not play audio: {e}")
    threading.Thread(target=run, daemon=True, name="playback").start()


class VoicePlayer:
    """Plays speech on one output device; can be cut off at any moment.
    Open and use it on the same thread.

    Works around two habits of soundcard on Windows: a write shorter than the free buffer space is
    followed by leftover sound, and closing drops whatever has not been heard yet.
    """

    def __init__(self, device: str, samplerate: int):
        self.device, self.samplerate = device, samplerate
        self._cap: int | None = None

    def __enter__(self) -> "VoicePlayer":
        if os.name == "nt":
            import ctypes
            ctypes.windll.ole32.CoInitializeEx(None, 0)
        import soundcard as sc
        speaker, missing = _find_device(self.device, sc.all_speakers() if self.device else [], sc.default_speaker)
        if missing:
            log.warning("output %s is not connected; using %s", missing, speaker.name)
        self._player = speaker.player(samplerate=self.samplerate, channels=1, blocksize=2048)
        self._out = self._player.__enter__()
        self._free = getattr(self._out, "_render_available_frames", None)   # Windows backend only
        if self._free:
            self._out._render_available_frames = lambda: min(self._free(), self._cap)
        return self

    def play(self, samples: np.ndarray, cancel: threading.Event) -> bool:
        """Blocks until everything is handed to the sound card. False if it was cut off."""
        samples = np.clip(samples, -1.0, 1.0).astype(np.float32)
        block, i = int(self.samplerate * BLOCK_S), 0
        while i < len(samples):
            if cancel.is_set():
                return False
            n = min(block, len(samples) - i)
            if self._free:
                n = min(n, self._free())
                if n <= 0:
                    time.sleep(0.005)
                    continue
                self._cap = n
            self._out.play(samples[i:i + n])
            i += n
        return True

    def finish(self, cancel: threading.Event) -> None:
        """Wait until the last word has been heard."""
        frames = int(getattr(self._out, "buffersize", 0) or self.samplerate * 0.2)
        self.play(np.zeros(frames, np.float32), cancel)

    def __exit__(self, *exc) -> None:
        self._player.__exit__(*exc)


class RecordingPlayer:
    """Plays a long recording on the Windows default output, with pause and jump.
    ``read(start, count)`` returns float samples at 16 kHz, empty at the end."""

    CHUNK = TARGET_SR // 2

    def __init__(self, read, on_error=lambda msg: None):
        self.read, self.on_error = read, on_error
        self.position = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def playing(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def play(self, start: int | None = None) -> None:
        self.pause()
        if start is not None:
            self.position = max(0, start)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(self._stop,), daemon=True, name="player")
        self._thread.start()

    def pause(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
            self._thread = None

    def _run(self, stop: threading.Event) -> None:
        try:
            with VoicePlayer("", TARGET_SR) as out:
                while not stop.is_set():
                    audio = self.read(self.position, self.CHUNK)
                    if not len(audio):
                        out.finish(stop)
                        break
                    if out.play(audio, stop):
                        self.position += len(audio)
        except Exception as e:
            log.exception("playback failed")
            self.on_error(f"Could not play the recording: {e}")


def list_devices() -> dict[str, list[str]]:
    try:
        import soundcard as sc
        return {"mics": [m.name for m in sc.all_microphones()],
                "speakers": [s.name for s in sc.all_speakers()]}
    except Exception as e:  # no audio backend (e.g. CI)
        log.warning("Audio devices unavailable: %s", e)
        return {"mics": [], "speakers": []}


class _SourceThread(threading.Thread):
    def __init__(self, name: str, open_recorder, out: collections.deque, lock: threading.Lock,
                 stop: threading.Event, on_error, allowed=None, moved=lambda: False):
        """``allowed(time)``: may the sound of that moment be kept? It is asked DELAY_S later and
        silence takes the place of the rest. ``moved()``: another device must be opened."""
        super().__init__(daemon=True, name=f"capture-{name}")
        self.open_recorder = open_recorder
        self.out, self.lock, self.stop_evt, self.on_error = out, lock, stop, on_error
        self.label = name
        self.allowed, self.moved = allowed, moved
        self.blocked = False    # the last block was replaced by silence
        self.problem = ""       # shown to the user while it lasts

    def run(self):
        if os.name == "nt":  # WASAPI needs COM initialised on every thread that records
            import ctypes
            ctypes.windll.ole32.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED
        frames = int(CAPTURE_SR * BLOCK_S)
        last_error = ""
        held: collections.deque = collections.deque()       # (time, block) waiting for a decision
        while not self.stop_evt.is_set():   # a Bluetooth headset can drop out and come back
            try:
                recorder, notice = self.open_recorder()
                rs = Resampler48to16()
                with recorder as rec:
                    while not self.stop_evt.is_set() and not self.moved():
                        data = rec.record(numframes=frames)
                        if self.problem != notice or last_error:
                            self.problem, last_error = notice, ""
                            log.info("capture %s running%s", self.label, f": {notice}" if notice else "")
                        mono = data.mean(axis=1) if data.ndim == 2 else data
                        held.append((time.monotonic() - BLOCK_S, rs(mono)))
                        while held and (not self.allowed or held[0][0] <= time.monotonic() - teams.DELAY_S):
                            at, y = held.popleft()
                            self.blocked = bool(self.allowed) and not self.allowed(at)
                            with self.lock:
                                self.out.append(np.zeros_like(y) if self.blocked else y)
            except Exception as e:
                if self.stop_evt.is_set():
                    break
                if str(e) != last_error:    # once, not on every retry
                    last_error = str(e)
                    log.exception("capture %s failed", self.label)
                    self.on_error(f"{self.label} capture failed: {e}")
                self.problem = f"{self.label} is not working, so it is not being recorded. Trying again…"
                self.stop_evt.wait(RETRY_S)


class AudioCapture:
    """Produces 16 kHz mono chunks on ``self.chunks`` (queue of np.float32 arrays)."""

    def __init__(self, source: str = "both", mic_name: str = "", speaker_name: str = "", on_error=None,
                 watcher: teams.TeamsWatcher | None = None):
        self.source = source
        self.teams = (watcher or teams.TeamsWatcher()) if source == "teams" else None
        self._opened = {"mic": "", "system": ""}    # Teams devices in use
        self.mic_name, self.speaker_name = mic_name, speaker_name
        self.on_error = on_error or (lambda msg: log.error(msg))
        self.chunks: queue.Queue[np.ndarray] = queue.Queue()
        self.level = 0.0
        self._sources: list[_SourceThread] = []
        self._mic_silent = False
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._buffers: dict[str, collections.deque] = {}
        self._lock = threading.Lock()

    @property
    def problem(self) -> str:
        """What is wrong with the sound right now, in words for the user. Empty when all is well."""
        out = [t.problem for t in self._sources if t.problem]
        if self.teams and self.teams.problem:
            out.insert(0, self.teams.problem)
        if self._mic_silent and not any(t.problem for t in self._sources if t.label == "Microphone"):
            out.append("The microphone is silent. Check that it is not muted, or choose another one in Settings.")
        return "\n".join(out)

    @property
    def status(self) -> str:
        """What is being recorded, when that depends on Teams."""
        return self.teams.status if self.teams else ""

    def _teams_device(self, kind: str, devices: list):
        """The device Teams uses, or None to use the one from Settings."""
        self._opened[kind] = wanted = getattr(self.teams, "mic_id" if kind == "mic" else "speaker_id", "")
        return next((d for d in devices if d.id == wanted), None) if wanted else None

    def _mic_recorder(self):
        import soundcard as sc
        if self.teams and (mic := self._teams_device("mic", sc.all_microphones())):
            return mic.recorder(samplerate=CAPTURE_SR, channels=1, blocksize=1024), ""
        mic, missing = _find_device(self.mic_name, sc.all_microphones() if self.mic_name else [],
                                    sc.default_microphone)
        notice = f"“{missing}” is not connected. Using “{mic.name}” as the microphone instead." if missing else ""
        return mic.recorder(samplerate=CAPTURE_SR, channels=1, blocksize=1024), notice

    def _loopback_recorder(self):
        import soundcard as sc
        spk, missing = self._teams_device("system", sc.all_speakers()) if self.teams else None, ""
        if spk is None:
            spk, missing = _find_device(self.speaker_name, sc.all_speakers() if self.speaker_name else [],
                                        sc.default_speaker)
        # by id: a headset's microphone can have the same name as its speaker
        loop = sc.get_microphone(id=spk.id, include_loopback=True)
        notice = f"“{missing}” is not connected. Recording the sound of “{spk.name}” instead." if missing else ""
        return loop.recorder(samplerate=CAPTURE_SR, blocksize=1024), notice

    def start(self) -> None:
        self._stop.clear()
        self._sources = []
        mic_rules, sound_rules = {}, {}
        if self.teams:
            self.teams.start()
            mic_rules = {"allowed": self.teams.hears_mic,
                         "moved": lambda: self.teams.mic_id != self._opened["mic"]}
            sound_rules = {"allowed": self.teams.hears_sound,
                           "moved": lambda: self.teams.speaker_id != self._opened["system"]}
        if self.source in ("mic", "both", "teams"):
            self._buffers["mic"] = collections.deque()
            self._sources.append(_SourceThread("Microphone", self._mic_recorder, self._buffers["mic"],
                                               self._lock, self._stop, self.on_error, **mic_rules))
        if self.source in ("system", "both", "teams"):
            self._buffers["system"] = collections.deque()
            self._sources.append(_SourceThread("System audio", self._loopback_recorder, self._buffers["system"],
                                               self._lock, self._stop, self.on_error, **sound_rules))
        mixer = threading.Thread(target=self._mix_loop, daemon=True, name="audio-mixer")
        self._threads = [*self._sources, mixer]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=2)
        self._threads.clear()
        if self.teams:
            self.teams.stop()

    @staticmethod
    def _take(buf: collections.deque, n: int) -> np.ndarray:
        """Pop exactly n samples (zero-padded) from a deque of arrays."""
        parts, have = [], 0
        while buf and have < n:
            a = buf.popleft()
            if have + len(a) > n:
                k = n - have
                buf.appendleft(a[k:])
                a = a[:k]
            parts.append(a)
            have += len(a)
        out = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        if len(out) < n:
            out = np.pad(out, (0, n - len(out)))
        return out

    @staticmethod
    def _size(buf: collections.deque) -> int:
        return sum(len(a) for a in buf)

    def _mix_loop(self) -> None:
        """Every 100 ms emit one block. The microphone (if any) sets the pace; loopback
        audio is mixed in when available (Windows sends nothing while the PC is silent).
        If the microphone stops delivering, the computer audio sets the pace until it is back."""
        n = int(TARGET_SR * BLOCK_S)
        clock = "mic" if "mic" in self._buffers else "system"
        next_t = mic_heard = time.monotonic()
        while not self._stop.is_set():
            with self._lock:
                on_clock = ready = self._size(self._buffers[clock]) >= n
                stalled = not ready and time.monotonic() - next_t > STALL_S
                if stalled:     # system: silence, keep time moving; mic: go on with the computer audio
                    ready = clock == "system" or any(self._size(b) >= n for b in self._buffers.values())
                if ready:
                    blocks = []
                    for name, buf in self._buffers.items():
                        if name != clock and self._size(buf) > TARGET_SR:  # drop backlog > 1 s
                            while self._size(buf) > n * 2:
                                buf.popleft()
                        blocks.append(self._take(buf, n))
                        if name == "mic" and on_clock and (np.max(np.abs(blocks[-1])) > SILENT_PEAK
                                                           or self._sources[0].blocked):
                            mic_heard = time.monotonic()
            self._mic_silent = clock == "mic" and time.monotonic() - mic_heard > SILENT_S
            if not ready:
                if stalled:
                    self.level = 0.0
                time.sleep(0.02)
                continue
            if on_clock or clock == "system":
                next_t = time.monotonic()
            mixed = np.sum(blocks, axis=0) if len(blocks) > 1 else blocks[0]
            peak = float(np.max(np.abs(mixed))) if len(mixed) else 0.0
            if peak > 1.0:
                mixed = mixed / peak
            self.level = float(np.sqrt(np.mean(mixed ** 2))) if len(mixed) else 0.0
            self.chunks.put(mixed.astype(np.float32))
