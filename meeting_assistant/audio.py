"""Audio capture from the microphone and from Windows system audio (WASAPI loopback).

* Physical meeting: microphone only.
* Teams / Zoom: "system" captures what the other participants say (whatever plays on
  your speakers/headset), "both" also adds your own microphone.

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

log = logging.getLogger(__name__)

TARGET_SR = 16000
CAPTURE_SR = 48000
BLOCK_S = 0.1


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
        speaker = sc.get_speaker(self.device) if self.device else sc.default_speaker()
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
                 stop: threading.Event, on_error):
        super().__init__(daemon=True, name=f"capture-{name}")
        self.open_recorder = open_recorder
        self.out, self.lock, self.stop_evt, self.on_error = out, lock, stop, on_error
        self.label = name

    def run(self):
        if os.name == "nt":  # WASAPI needs COM initialised on every thread that records
            import ctypes
            ctypes.windll.ole32.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED
        rs = Resampler48to16()
        frames = int(CAPTURE_SR * BLOCK_S)
        try:
            with self.open_recorder() as rec:
                while not self.stop_evt.is_set():
                    data = rec.record(numframes=frames)
                    mono = data.mean(axis=1) if data.ndim == 2 else data
                    y = rs(mono)
                    with self.lock:
                        self.out.append(y)
        except Exception as e:
            log.exception("capture %s failed", self.label)
            self.on_error(f"{self.label} capture failed: {e}")


class AudioCapture:
    """Produces 16 kHz mono chunks on ``self.chunks`` (queue of np.float32 arrays)."""

    def __init__(self, source: str = "both", mic_name: str = "", speaker_name: str = "", on_error=None):
        self.source = source
        self.mic_name, self.speaker_name = mic_name, speaker_name
        self.on_error = on_error or (lambda msg: log.error(msg))
        self.chunks: queue.Queue[np.ndarray] = queue.Queue()
        self.level = 0.0
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._buffers: dict[str, collections.deque] = {}
        self._lock = threading.Lock()

    def _mic_recorder(self):
        import soundcard as sc
        mic = sc.get_microphone(self.mic_name) if self.mic_name else sc.default_microphone()
        return mic.recorder(samplerate=CAPTURE_SR, channels=1, blocksize=1024)

    def _loopback_recorder(self):
        import soundcard as sc
        spk = sc.get_speaker(self.speaker_name) if self.speaker_name else sc.default_speaker()
        loop = sc.get_microphone(id=str(spk.name), include_loopback=True)
        return loop.recorder(samplerate=CAPTURE_SR, blocksize=1024)

    def start(self) -> None:
        self._stop.clear()
        if self.source in ("mic", "both"):
            self._buffers["mic"] = collections.deque()
            self._threads.append(_SourceThread("Microphone", self._mic_recorder, self._buffers["mic"],
                                               self._lock, self._stop, self.on_error))
        if self.source in ("system", "both"):
            self._buffers["system"] = collections.deque()
            self._threads.append(_SourceThread("System audio", self._loopback_recorder, self._buffers["system"],
                                               self._lock, self._stop, self.on_error))
        mixer = threading.Thread(target=self._mix_loop, daemon=True, name="audio-mixer")
        self._threads.append(mixer)
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=2)
        self._threads.clear()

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
        audio is mixed in when available (Windows sends nothing while the PC is silent)."""
        n = int(TARGET_SR * BLOCK_S)
        clock = "mic" if "mic" in self._buffers else "system"
        next_t = time.monotonic()
        while not self._stop.is_set():
            with self._lock:
                ready = self._size(self._buffers[clock]) >= n
                if not ready and clock == "system" and time.monotonic() - next_t > 0.5:
                    ready = True  # silence on system audio: keep time moving
                if ready:
                    blocks = []
                    for name, buf in self._buffers.items():
                        if name != clock and self._size(buf) > TARGET_SR:  # drop backlog > 1 s
                            while self._size(buf) > n * 2:
                                buf.popleft()
                        blocks.append(self._take(buf, n))
            if not ready:
                time.sleep(0.02)
                continue
            next_t = time.monotonic()
            mixed = np.sum(blocks, axis=0) if len(blocks) > 1 else blocks[0]
            peak = float(np.max(np.abs(mixed))) if len(mixed) else 0.0
            if peak > 1.0:
                mixed = mixed / peak
            self.level = float(np.sqrt(np.mean(mixed ** 2))) if len(mixed) else 0.0
            self.chunks.put(mixed.astype(np.float32))
