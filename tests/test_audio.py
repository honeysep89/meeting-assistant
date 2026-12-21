import collections

import numpy as np

from meeting_assistant.audio import AudioCapture, Resampler48to16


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
