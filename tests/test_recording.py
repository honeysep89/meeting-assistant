import wave

import numpy as np
import pytest

from meeting_assistant import analysis
from meeting_assistant.analysis import Analyzer, Cancelled, join_turns
from meeting_assistant.asr import AsrResult
from meeting_assistant.config import Settings
from meeting_assistant.recording import BLOCK, Recording, RecordingWriter, recording_path
from meeting_assistant.storage import Segment, Store

KEY = b"k" * 32


def tone(seconds, hz=200):
    return (0.3 * np.sin(2 * np.pi * hz * np.arange(int(seconds * 16000)) / 16000)).astype(np.float32)


def record(meeting_id, audio, key=KEY):
    w = RecordingWriter(meeting_id, key)
    for i in range(0, len(audio), 1600):
        w.write(audio[i:i + 1600])
    w.close()
    return recording_path(meeting_id)


def test_recording_roundtrip_is_lossless_and_encrypted(tmp_path):
    audio = np.random.default_rng(0).normal(0, 0.1, 25 * 16000).astype(np.float32)
    path = record(1, audio)
    want = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    r = Recording(path, KEY)
    assert r.seconds == 25 and np.array_equal(r.read(), want)
    assert np.array_equal(r.read(BLOCK - 100, 300), want[BLOCK - 100:BLOCK + 200])  # across two blocks
    assert len(r.read(r.samples - 10, 500)) == 10 and len(r.read(r.samples, 500)) == 0
    raw = path.read_bytes()
    assert b"fLaC" not in raw and want[:50].tobytes() not in raw
    r.save_wav(tmp_path / "a.wav")
    with wave.open(str(tmp_path / "a.wav")) as w:
        assert w.getframerate() == 16000 and w.readframes(10 ** 9) == want.tobytes()
    with pytest.raises(ValueError, match="another Windows user"):
        Recording(path, b"x" * 32).read()


def test_recording_cut_off_by_a_crash_keeps_the_rest():
    path = record(2, tone(25))
    path.write_bytes(path.read_bytes()[:-20])
    r = Recording(path, KEY)
    assert r.seconds == 20 and len(r.read()) == 20 * 16000


def test_blocks_cannot_be_reordered():
    path = record(3, tone(20))
    r = Recording(path, KEY)
    r._blocks.reverse()
    with pytest.raises(ValueError):
        r._block(0)


def test_full_disk_is_reported_once_and_does_not_raise(monkeypatch):
    msgs = []
    monkeypatch.setattr("meeting_assistant.recording._to_flac", lambda a: (_ for _ in ()).throw(OSError("disk full")))
    w = RecordingWriter(4, KEY, on_error=msgs.append)
    for _ in range(300):
        w.write(tone(0.1))
    w.close()
    assert len(msgs) == 1 and "disk full" in msgs[0]


def test_join_turns():
    out = join_turns([(0, 4), (4.5, 8), (8, 9), (20, 70)], [0, 0, 1, 1])
    assert out == [(0, 8, 0), (8, 9, 1), (20, 45.0, 1), (45.0, 70, 1)]


# ---------------------------------------------------------------- the whole analysis, without the real networks

class FakeModels:
    class asr:
        @staticmethod
        def transcribe(a):
            return AsrResult("hello", "en", 1.0)
    translator = None

    def load(self, settings, status):
        pass


@pytest.fixture
def recorded(monkeypatch):
    st = Store()
    mid = st.create_meeting("Weekly", "mic")
    audio = np.concatenate([tone(5, 200), tone(5, 400), tone(5, 200), tone(5, 800)])
    record(mid, audio, st.key)
    st.end_meeting(mid)
    monkeypatch.setattr(analysis, "missing_models", lambda: [])
    monkeypatch.setattr(analysis, "find_turns", lambda a, p, c: [(0, 5), (5, 10), (10, 15), (15, 20)])

    class Tracker:
        def __init__(self, settings):
            pass

        def embed(self, a):
            hz = np.argmax(np.abs(np.fft.rfft(a))) * 16000 / len(a)
            return np.eye(3, dtype=np.float32)[{200: 0, 400: 1, 800: 2}[round(hz)]]
    monkeypatch.setattr(analysis, "SpeakerTracker", Tracker)
    return st, mid


def test_analysis_counts_and_names_people(recorded):
    st, mid = recorded
    st.remember_voice("S.Ali", np.array([0, 1, 0], np.float32))
    aid = Analyzer(Settings(my_name="S.Ali"), FakeModels(), st).run(mid)
    m = st.get_meeting(aid)
    assert [m.speaker(s.speaker_key) for s in m.segments] == ["Speaker 1", "S.Ali", "Speaker 1", "Speaker 2"]
    assert m.me == "S.Ali" and m.is_me(m.segments[1].speaker_key)
    assert st.speaker_clip(aid, 1) is not None
    assert [x["id"] for x in st.list_meetings()] == [mid]           # not a second meeting in History
    assert st.get_meeting(mid).segments == [] and st.search("hello") == []
    again = Analyzer(Settings(), FakeModels(), st).run(mid)
    assert st.analysis_of(mid) == again and Store().get_meeting(again).segments
    st.delete_meeting(mid)
    assert st.get_meeting(again) is None and not recording_path(mid).exists()


def test_analysis_can_be_cancelled_and_leaves_nothing(recorded):
    st, mid = recorded
    a = Analyzer(Settings(), FakeModels(), st)
    a.cancel.set()
    with pytest.raises(Cancelled):
        a.run(mid)
    assert st.analysis_of(mid) is None


def test_analysis_uses_names_from_the_live_meeting(recorded):
    st, mid = recorded
    st.set_speaker(mid, 1, "Ahmed", np.array([1, 0, 0], np.float32))
    m = st.get_meeting(Analyzer(Settings(), FakeModels(), st).run(mid))
    assert m.speaker(m.segments[0].speaker_key) == "Ahmed"


def test_deleting_the_audio_keeps_the_meeting(recorded):
    st, mid = recorded
    st.add_segment(mid, Segment(0, 0, 5, 1, "en", "live text"))
    Analyzer(Settings(), FakeModels(), st).run(mid)
    st.delete_recording(mid)
    assert st.analysis_of(mid) is None and st.get_meeting(mid).segments and not recording_path(mid).exists()


def test_noise_is_removed_first_only_when_asked(recorded, monkeypatch):
    st, mid = recorded
    seen = []

    class FakeDenoiser:
        CONTEXT = 16000

        def clean(self, audio, before):
            seen.append((len(audio), len(before)))
            return audio
    monkeypatch.setattr(analysis, "Denoiser", FakeDenoiser)
    Analyzer(Settings(), FakeModels(), st).run(mid)
    assert not seen
    Analyzer(Settings(), FakeModels(), st).run(mid, denoise=True)
    assert seen == [(20 * 16000, 0)]
