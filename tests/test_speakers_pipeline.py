"""Uses the real VAD and speaker models with espeak-ng voices standing in for people."""
import queue
import time

import numpy as np
import pytest

from meeting_assistant.asr import AsrResult
from meeting_assistant.config import Settings
from meeting_assistant.pipeline import MeetingSession, Models
from meeting_assistant.recording import Recording, recording_path
from meeting_assistant.speakers import SpeakerTracker
from meeting_assistant.storage import Store
from tests.conftest import have_models, tts

pytestmark = pytest.mark.skipif(not have_models(), reason="speaker/VAD models not downloaded")

EN = "We need to upgrade the firewall and move the servers to the new data center before the end of the month."
EN2 = "I agree. I will prepare the change request and send it to the security team on Sunday morning."


def test_tracker_separates_two_voices(models):
    tr = SpeakerTracker(Settings())
    a1, a2 = tts(EN, "en-us", 150, 20), tts(EN2, "en-us", 150, 20)
    b1, b2 = tts(EN, "en-us+f4", 170, 90), tts(EN2, "en-us+f4", 170, 90)
    keys = [tr.assign(x)[0] for x in (a1, b1, a2, b2)]
    assert keys[0] == keys[2] and keys[1] == keys[3] and keys[0] != keys[1]
    assert tr.count == 2


def test_known_voice_recognised(models):
    tr = SpeakerTracker(Settings())
    emb = tr.embed(tts(EN, "en-us+f4", 170, 90))
    tr2 = SpeakerTracker(Settings(), known_voices={"Sara": emb})
    k, _ = tr2.assign(tts(EN2, "en-us+f4", 170, 90))
    assert tr2.clusters[k].name == "Sara"
    k2, _ = tr2.assign(tts(EN2, "en-us", 150, 20))
    assert tr2.clusters[k2].name.startswith("Speaker")


def test_short_utterance_goes_to_last_speaker(models):
    tr = SpeakerTracker(Settings())
    k, _ = tr.assign(tts(EN, "en-us", 150, 20))
    assert tr.assign(np.zeros(8000, np.float32))[0] == k


class FakeAsr:
    device = "cpu"

    def __init__(self):
        self.n = 0

    def transcribe(self, audio):
        self.n += 1
        return AsrResult("لازم نرقي الفايروول", "ar", 0.9) if self.n % 2 else AsrResult("OK, agreed", "en", 0.9)


class FakeTranslator:
    def translate_all(self, text, src, targets):
        return {t: f"<{t}>{text}" for t in targets if t != src}


class FakeCapture:
    def __init__(self, audio):
        self.chunks = queue.Queue()
        for i in range(0, len(audio), 1600):
            self.chunks.put(audio[i:i + 1600])
        self.level = 0.1

    def start(self):
        pass

    def stop(self):
        pass


def test_pipeline_end_to_end(models, monkeypatch):
    sil = np.zeros(16000, np.float32)
    audio = np.concatenate([sil, tts(EN, "en-us", 150, 20), sil, tts(EN2, "en-us+f4", 170, 90), sil,
                            tts(EN2, "en-us", 150, 20), sil]).astype(np.float32)
    import meeting_assistant.pipeline as pl
    monkeypatch.setattr(pl, "AudioCapture", lambda *a, **k: FakeCapture(audio))
    models_ = Models()
    models_.asr, models_.translator = FakeAsr(), FakeTranslator()
    models_.settings_sig = (Settings().whisper_model, "auto", Settings().translation_model)
    store = Store()
    got, speakers = [], []
    s = MeetingSession(Settings(expected_speakers=2), models_, store, "Test", on_segment=lambda seg, n: got.append((seg, n)),
                       on_speakers=speakers.append, on_status=lambda m: None)
    mid = s.start()
    time.sleep(1.0)
    s.stop()
    assert len(got) == 3
    seg0 = got[0][0]
    assert seg0.lang == "ar" and seg0.translations == {"en": "<en>لازم نرقي الفايروول", "ur": "<ur>لازم نرقي الفايروول"}
    assert got[0][0].speaker_key == got[2][0].speaker_key != got[1][0].speaker_key
    assert seg0.start == pytest.approx(1.0, abs=0.3)
    m = Store().get_meeting(mid)
    assert len(m.segments) == 3 and m.ended_at and len(m.speakers) == 2
    rec = Recording(recording_path(mid), store.key)     # the sound of the whole meeting was kept
    assert rec.seconds == pytest.approx(len(audio) / 16000, abs=0.1)
    assert np.abs(rec.read() / 32767 - audio[:rec.samples]).max() < 1e-3
    s.rename_speaker(1, "Ahmed")
    assert Store().get_meeting(mid).speakers[1] == "Ahmed"


def test_nothing_is_recorded_when_switched_off(models, monkeypatch):
    import meeting_assistant.pipeline as pl
    monkeypatch.setattr(pl, "AudioCapture", lambda *a, **k: FakeCapture(np.zeros(16000, np.float32)))
    models_ = Models()
    models_.load = lambda *a: None
    s = MeetingSession(Settings(save_audio=False), models_, Store(), "Test", *[lambda *a: None] * 3)
    mid = s.start()
    s.stop()
    assert not recording_path(mid).exists()
