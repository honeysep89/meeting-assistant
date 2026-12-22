"""Conversation mode logic with stand-in models and sound card; the real voice detector is used."""
import io
import sys
import tarfile
import threading
import time
import types

import numpy as np
import pytest

from meeting_assistant import conversation as conv
from meeting_assistant import voice
from meeting_assistant.asr import AsrResult, merge_lookalikes
from meeting_assistant.audio import VoicePlayer
from meeting_assistant.config import Settings
from meeting_assistant.conversation import ME, THEM, ConversationSession
from meeting_assistant.storage import Store
from tests.conftest import have_models, tts
from tests.test_speakers_pipeline import FakeCapture

needs_vad = pytest.mark.skipif(not have_models(), reason="VAD model not downloaded")


class FakeAsr:
    device = "cpu"

    def __init__(self, results):
        self.results, self.languages = list(results), []

    def transcribe(self, audio, languages=None):
        self.languages.append(languages)
        return self.results.pop(0)


class FakeTranslator:
    def translate(self, text, src, tgt):
        return f"<{tgt}>{text}"


class FakeVoice:
    def __init__(self):
        self.said = []

    def stream(self, text, lang, voice_name="female", speed=1.0):
        self.said.append((text, lang, voice_name))
        yield voice.Speech(np.zeros(1600, np.float32), 16000)


class FakePlayer:
    """Records which device played; ``seconds`` is how long each sentence takes."""
    devices, seconds = [], 0.0

    def __init__(self, device, samplerate):
        FakePlayer.devices.append(device)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def play(self, samples, cancel):
        return not cancel.wait(self.seconds)

    def finish(self, cancel):
        pass


class FakeModels:
    def __init__(self, results):
        self.asr, self.translator, self.voice = FakeAsr(results), FakeTranslator(), FakeVoice()

    def load(self, settings, status):
        pass

    def load_voice(self):
        return self.voice


@pytest.fixture
def player(monkeypatch):
    FakePlayer.devices, FakePlayer.seconds = [], 0.0
    monkeypatch.setattr(conv, "VoicePlayer", FakePlayer)
    return FakePlayer


def run(settings, results, audio, monkeypatch, who=None, store=None, seconds=3.0):
    cap = FakeCapture(audio)
    monkeypatch.setattr(conv, "AudioCapture", lambda *a, **k: cap)
    models_, turns, voices, states, errors = FakeModels(results), [], [], [], []
    s = ConversationSession(settings, models_, store, turns.append, lambda i, t: voices.append(i), states.append,
                            errors.append)
    s.who = who
    s.start()
    time.sleep(seconds)
    s.stop()
    return types.SimpleNamespace(models=models_, turns=turns, voices=voices, states=states, status=errors, session=s)


def two_sentences():
    sil = np.zeros(16000, np.float32)
    return np.concatenate([sil, tts("Good morning, how are you today?", "en-us"), sil,
                           tts("I am fine, thank you very much.", "en-us+f4"), sil]).astype(np.float32)


@needs_vad
def test_both_directions(models, player, monkeypatch):
    s = Settings(conv_hear="ur", conv_pause_mic=False, conv_my_output="Headset", conv_their_output="Speaker")
    store = Store()
    r = run(s, [AsrResult("صباح الخير", "ar", 1.0), AsrResult("Good morning", "en", 1.0)], two_sentences(),
            monkeypatch, store=store)
    assert [(t.side, t.lang, t.target) for t in r.turns] == [(THEM, "ar", "ur"), (ME, "en", "ar")]
    assert r.models.voice.said == [("<ur>صباح الخير", "ur", "female"), ("<ar>Good morning", "ar", "male")]
    assert player.devices == ["Headset", "Speaker"] and r.voices == [0, 1]
    assert r.models.asr.languages[0] == ["ar", "en", "ur"]
    assert "speaking" in r.states and r.states[-1] == "listening"
    m = Store().get_meeting(r.session.meeting_id)       # saved to disk
    assert m.title.startswith("Conversation ") and m.ended_at
    assert m.speakers == {ME: "Me", THEM: "Other person"}
    assert [(g.speaker_key, g.text, g.translations) for g in m.segments] == [
        (THEM, "صباح الخير", {"ur": "<ur>صباح الخير"}), (ME, "Good morning", {"ar": "<ar>Good morning"})]


@needs_vad
def test_first_word_is_kept_when_the_detector_reacts_late(models, player, monkeypatch):
    audio, heard = two_sentences(), []
    r = FakeModels([None, None])
    r.asr.transcribe = lambda a, languages=None: heard.append(a)
    monkeypatch.setattr(conv, "AudioCapture", lambda *a, **k: FakeCapture(audio))
    s = ConversationSession(Settings(), r, None, *[lambda *a: None] * 4)
    s.start()
    time.sleep(1)
    s.stop()
    speech_at = np.argmax(np.abs(audio) > 0.02)
    assert len(heard) == 2
    # the clip is an exact piece of the recording that begins before the first sound
    pos = next(i for i in range(0, speech_at) if np.array_equal(audio[i:i + 8000], heard[0][:8000]))
    assert np.array_equal(audio[pos:pos + len(heard[0])], heard[0])
    assert speech_at - pos >= 0.2 * 16000


@needs_vad
def test_fixed_speaker_and_not_saved(models, player, monkeypatch):
    store = Store()
    r = run(Settings(conv_save=False, conv_pause_mic=False), [None, AsrResult("hello", "en", 1.0)], two_sentences(),
            monkeypatch, who=ME, store=store)
    assert r.models.asr.languages == [["en", "ur"]] * 2
    assert len(r.turns) == 1 and not store.list_meetings()


@needs_vad
def test_microphone_ignored_while_translation_plays(models, player, monkeypatch):
    """The second sentence arrives while the first translation plays: with loudspeakers that is echo."""
    player.seconds = 1.5
    audio = two_sentences()
    first = len(audio) // 2

    class Paced(FakeCapture):
        def start(self):
            self.chunks.queue.clear()
            blocks = [audio[i:i + 1600] for i in range(0, len(audio), 1600)]

            def feed():
                for i, b in enumerate(blocks):
                    if i == first // 1600:              # the rest is "heard" during playback
                        while not sess[0]._playing.is_set():
                            self.chunks.put(np.zeros(1600, np.float32))
                            time.sleep(0.02)
                    self.chunks.put(b)
            threading.Thread(target=feed, daemon=True).start()

    for pause, expected in ((True, 1), (False, 2)):
        sess, turns = [], []
        cap = Paced(audio)
        monkeypatch.setattr(conv, "AudioCapture", lambda *a, **k: cap)
        res = [AsrResult("one", "en", 1.0), AsrResult("two", "en", 1.0)]
        s = ConversationSession(Settings(conv_pause_mic=pause), FakeModels(res), None, turns.append,
                                lambda *a: None, lambda *a: None, lambda *a: None)
        sess.append(s)
        s.start()
        time.sleep(2.5)
        s.stop()
        assert len(turns) == expected, f"pause={pause}"


@needs_vad
def test_stop_voice_cuts_playback_and_continues(models, player, monkeypatch):
    player.seconds = 30
    cap = FakeCapture(two_sentences())
    monkeypatch.setattr(conv, "AudioCapture", lambda *a, **k: cap)
    m = FakeModels([AsrResult("one", "en", 1.0), AsrResult("two", "en", 1.0)])
    s = ConversationSession(Settings(conv_pause_mic=False), m, None, lambda t: None, lambda *a: None,
                            lambda *a: None, lambda *a: None)
    s.start()
    time.sleep(1.5)
    assert s._playing.is_set()
    s.stop_voice()
    time.sleep(0.3)
    assert not s._playing.is_set() and s._to_speak.empty()
    t0 = time.monotonic()
    s.stop()
    assert time.monotonic() - t0 < 5


def test_voice_player_writes_exact_blocks(monkeypatch):
    """soundcard fills all free space on each write, so short writes must be capped to what we have."""
    class Out:
        buffersize = 3000

        def __init__(self):
            self.frames = []

        def _render_available_frames(self):
            return 1000

        def play(self, data):
            while len(data):
                n = self._render_available_frames()
                assert n <= len(data), "would play leftover sound"
                self.frames.append(data[:n])
                data = data[n:]

    out = Out()
    ctx = types.SimpleNamespace(__enter__=lambda: out, __exit__=lambda *a: None)
    spk = types.SimpleNamespace(player=lambda **k: ctx)
    monkeypatch.setitem(sys.modules, "soundcard", types.SimpleNamespace(
        all_speakers=lambda: [], default_speaker=lambda: spk))
    x = np.linspace(-1, 1, 4567, dtype=np.float32)
    with VoicePlayer("", 16000) as p:
        assert p.play(x, threading.Event())
        p.finish(threading.Event())
    got = np.concatenate(out.frames)
    assert np.array_equal(got[:4567], x) and len(got) == 4567 + 3000 and not got[4567:].any()


def test_urdu_heard_as_hindi_counts_as_urdu():
    p = merge_lookalikes({"hi": 0.68, "ur": 0.2, "en": 0.05, "ar": 0.07}, ["ar", "en", "ur"])
    assert max(("ar", "en", "ur"), key=p.get) == "ur" and p["ur"] == pytest.approx(0.88)
    p = {"hi": 0.6, "en": 0.3}
    assert merge_lookalikes(dict(p), ["ar", "en"]) == p       # meetings without Urdu are unchanged


def test_numbers_are_written_as_words():
    assert voice.speakable("الساعة 10", "ar") == "الساعة عشرة"
    assert voice.speakable("السعر 2,500 ريال", "ar") == "السعر ألفان وخمسمائة ريال"
    assert voice.speakable("١٠ أجهزة", "ar") == "عشرة أجهزة"
    assert voice.speakable("10.0.0.1 و 10:30", "ar") == "10.0.0.1 و 10:30"
    assert voice.speakable("10 بجے، 250 روپے", "ur") == "دس بجے، 250 روپے"
    assert voice.speakable("at 10", "en") == "at 10"


def test_arabic_voice_works_without_num2words(monkeypatch):
    monkeypatch.setitem(sys.modules, "num2words", None)     # makes the import fail
    assert voice.speakable("الساعة 10", "ar") == "الساعة 10"


def test_spoken_chunks():
    assert voice.spoken_chunks("آپ کیسے ہیں؟ میں ٹھیک ہوں۔ ...") == ["آپ کیسے ہیں؟", "میں ٹھیک ہوں۔"]
    assert [len(c.split()) for c in voice.spoken_chunks("word " * 60)] == [25, 25, 10]


def _fake_release(tmp_path, monkeypatch, sha=None):
    import hashlib
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as t:
        info = tarfile.TarInfo("v/a.onnx")
        info.size = 3
        t.addfile(info, io.BytesIO(b"abc"))
    (tmp_path / "v.tar.bz2").write_bytes(buf.getvalue())
    monkeypatch.setattr(voice, "RELEASE", tmp_path.as_uri())
    monkeypatch.setattr(voice, "PACKAGES", {"v": (sha or hashlib.sha256(buf.getvalue()).hexdigest(), ["a.onnx"])})


def test_download_voices(tmp_path, monkeypatch):
    _fake_release(tmp_path, monkeypatch)
    assert voice.missing_voices() == ["v"]
    voice.download_voices(lambda m: None)
    assert voice.missing_voices() == []
    assert [p.name for p in voice.models_dir().iterdir()] == ["v"]


def test_damaged_download_is_rejected(tmp_path, monkeypatch):
    _fake_release(tmp_path, monkeypatch, sha="0" * 64)
    with pytest.raises(RuntimeError, match="damaged"):
        voice.download_voices(lambda m: None)
    assert voice.missing_voices() == ["v"] and not list(voice.models_dir().iterdir())
