"""End-to-end with the real Whisper + NLLB models (slow; skipped unless downloaded).

    MA_TEST_MODELS=<folder with whisper-large-v3-turbo, nllb-…, *.onnx> pytest tests/test_real_models.py
"""
import time

import numpy as np
import pytest

from meeting_assistant.config import Settings
from meeting_assistant.pipeline import MeetingSession, Models
from meeting_assistant.storage import Store
from tests.conftest import TEST_MODELS, have_models, tts
from tests.test_speakers_pipeline import FakeCapture

pytestmark = pytest.mark.skipif(
    not (have_models() and (TEST_MODELS / "whisper-large-v3-turbo").is_dir()
         and (TEST_MODELS / "nllb-200-distilled-1.3B-ct2-int8").is_dir()),
    reason="real models not downloaded")


@pytest.fixture
def real_models(app_home):
    import os
    md = app_home / "models"
    md.mkdir(parents=True, exist_ok=True)
    for f in TEST_MODELS.iterdir():
        os.symlink(f, md / f.name)


def test_real_meeting(real_models, monkeypatch):
    s = Settings(whisper_model="large-v3-turbo", device="cpu", beam_size=1)
    sil = np.zeros(16000, np.float32)
    en = tts("We need to enable multi factor authentication on the firewall before Thursday.", "en-us", 150, 20)
    en2 = tts("I will prepare the change request and send it to the security team on Sunday.", "en-us+f4", 170, 90)
    audio = np.concatenate([sil, en, sil, en2, sil]).astype(np.float32)
    import meeting_assistant.pipeline as pl
    monkeypatch.setattr(pl, "AudioCapture", lambda *a, **k: FakeCapture(audio))
    got = []
    sess = MeetingSession(s, Models(), Store(), "Real", on_segment=lambda seg, n: got.append(seg),
                          on_speakers=lambda n: None, on_status=print)
    sess.start()
    time.sleep(0.5)
    sess.stop()
    for g in got:
        print(g.lang, g.text, g.translations)
    assert len(got) == 2 and all(g.lang == "en" for g in got)
    assert "firewall" in got[0].text.lower() and "change request" in got[1].text.lower()
    assert set(got[0].translations) == {"ur"}  # default targets: English + Urdu
    assert got[0].speaker_key != got[1].speaker_key


def test_real_voices_are_understood(real_models):
    """Each voice says a sentence and Whisper must hear the same language and key words."""
    from scipy.signal import resample_poly

    from meeting_assistant.voice import VoiceEngine, missing_voices
    if missing_voices():
        pytest.skip("voices not downloaded")
    m = Models()
    m.load(Settings(whisper_model="large-v3-turbo", device="cpu", beam_size=1))
    v = VoiceEngine()
    for lang, text, word in (("ar", "سأرسل لك التقرير غداً صباحاً إن شاء الله.", "التقرير"),
                             ("ur", "میں کل صبح آپ کو رپورٹ بھیج دوں گا۔", "رپورٹ"),
                             ("en", "I will send you the report tomorrow morning.", "report")):
        sp = v.synthesize(text, lang)
        g = np.gcd(sp.samplerate, 16000)
        heard = m.asr.transcribe(resample_poly(sp.samples, 16000 // g, sp.samplerate // g).astype(np.float32),
                                 languages=["ar", "en", "ur"])
        assert heard.lang == lang and word in heard.text


def test_real_translation_saudi_arabic(real_models):
    from meeting_assistant.translate import Translator
    t = Translator(Settings(device="cpu"))
    out = t.translate_all("ابي منك ترسل لي التقرير بكرة الصبح إن شاء الله", "ar", ["en", "ur"])
    assert "report" in out["en"].lower() and "tomorrow" in out["en"].lower()
    assert " ." not in out["en"] and out["ur"]
    assert "MFA" in t.translate("We must enable MFA by Thursday.", "en", "ar")
