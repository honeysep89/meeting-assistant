import collections
import sys
import time
import types

import numpy as np
import pytest

from meeting_assistant import audio
from meeting_assistant.audio import CAPTURE_SR, AudioCapture, Resampler48to16


def test_resampler_keeps_frequency_and_length():
    sr = 48000
    t = np.arange(sr * 2) / sr
    x = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    rs = Resampler48to16()
    y = np.concatenate([rs(x[i:i + 4800]) for i in range(0, len(x), 4800)])
    assert abs(len(y) - 32000) <= 2
    spec = np.abs(np.fft.rfft(y[1000:17000]))
    peak_hz = np.argmax(spec) * 16000 / 16000
    assert abs(peak_hz - 1000) < 5


def test_resampler_rejects_above_nyquist():
    sr = 48000
    t = np.arange(sr) / sr
    x = np.sin(2 * np.pi * 12000 * t).astype(np.float32)  # would alias at 16 kHz
    y = Resampler48to16()(x)
    assert np.sqrt(np.mean(y[200:] ** 2)) < 0.05


def test_take_pads_and_splits():
    d = collections.deque([np.ones(3, np.float32), np.ones(5, np.float32) * 2])
    a = AudioCapture._take(d, 4)
    assert a.tolist() == [1, 1, 1, 2] and AudioCapture._size(d) == 4
    b = AudioCapture._take(d, 6)
    assert b.tolist() == [2, 2, 2, 2, 0, 0]


# ---------------------------------------------------------------- missing and failing devices
class FakeDevice:
    """Delivers a constant level in real time; ``fail_after`` blocks later it is unplugged once."""

    def __init__(self, name, value, id=None, fail_after=None):
        self.name, self.value, self.id, self.fail_after = name, value, id or name, fail_after
        self.opened = 0

    def recorder(self, **_):
        self.opened += 1
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def record(self, numframes):
        if self.fail_after is not None:
            self.fail_after -= 1
            if self.fail_after < 0:
                self.fail_after = None
                raise RuntimeError("device unplugged")
        time.sleep(numframes / CAPTURE_SR / 5)      # five times faster than real time
        return np.full((numframes, 1), self.value, np.float32)


@pytest.fixture
def sound(monkeypatch):
    """A PC with a laptop microphone and a speaker. Tests change the lists."""
    pc = types.SimpleNamespace(mics=[FakeDevice("Laptop mic", 0.1)], speakers=[FakeDevice("Laptop speaker", 0.3)])

    def default(devices):
        if not devices:
            raise RuntimeError("no device")
        return devices[0]

    def get_microphone(id, include_loopback=False):
        return next(d for d in (pc.speakers if include_loopback else []) + pc.mics if d.id == id)

    monkeypatch.setitem(sys.modules, "soundcard", types.SimpleNamespace(
        all_microphones=lambda: pc.mics, all_speakers=lambda: pc.speakers, get_microphone=get_microphone,
        default_microphone=lambda: default(pc.mics), default_speaker=lambda: default(pc.speakers)))
    monkeypatch.setattr(audio, "RETRY_S", 0.1)
    return pc


def _run(cap, seconds):
    cap.start()
    time.sleep(seconds)
    problem = cap.problem
    cap.stop()
    chunks = []
    while not cap.chunks.empty():
        chunks.append(cap.chunks.get())
    return (np.concatenate(chunks) if chunks else np.zeros(0, np.float32)), problem


def test_missing_headset_uses_the_default_microphone(sound):
    out, problem = _run(AudioCapture("mic", "Headset (UGREEN)"), 0.5)
    assert np.median(out) == pytest.approx(0.1, abs=0.01)
    assert "Headset (UGREEN)" in problem and "Laptop mic" in problem


def test_connected_headset_is_used_without_warning(sound):
    sound.mics.append(FakeDevice("Headset (UGREEN)", 0.2))
    out, problem = _run(AudioCapture("mic", "Headset (UGREEN)"), 0.5)
    assert np.median(out) == pytest.approx(0.2, abs=0.01) and problem == ""


def test_computer_audio_is_recorded_when_no_microphone_works(sound):
    sound.mics.clear()
    errors = []
    out, problem = _run(AudioCapture("both", on_error=errors.append), 1.5)
    assert np.median(out) == pytest.approx(0.3, abs=0.01) and len(out) > 16000
    assert "Microphone is not working" in problem and len(errors) == 1


def test_recording_continues_after_the_microphone_drops_out(sound):
    mic = sound.mics[0] = FakeDevice("Laptop mic", 0.1, fail_after=5)
    out, problem = _run(AudioCapture("mic"), 1.0)
    assert mic.opened == 2 and len(out) > 16000 and problem == ""


def test_computer_audio_is_not_the_microphone_with_the_same_name(sound):
    sound.speakers.append(FakeDevice("Headset (UGREEN)", 0.4, id="out"))
    sound.mics.append(FakeDevice("Headset (UGREEN)", 0.2, id="in"))
    out, _ = _run(AudioCapture("system", speaker_name="Headset (UGREEN)"), 0.5)
    assert np.median(out) == pytest.approx(0.4, abs=0.01)


def test_silent_microphone_is_reported(sound, monkeypatch):
    monkeypatch.setattr(audio, "SILENT_S", 0.3)
    sound.mics[0].value = 0.0
    assert "silent" in _run(AudioCapture("both"), 0.8)[1]
    sound.mics[0].value = 0.01
    assert _run(AudioCapture("both"), 0.8)[1] == ""
