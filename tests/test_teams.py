import time
import types

import numpy as np
import pytest

from meeting_assistant import teams
from meeting_assistant.audio import AudioCapture
from meeting_assistant.teams import TeamsSession, TeamsWatcher, is_mic_button, is_muted

from .test_audio import FakeDevice, _run, sound  # noqa: F401  (fixture)


@pytest.mark.parametrize("name, muted", [
    ("Mute mic", False), ("Unmute mic", True), ("Unmute (Ctrl+Shift+M)", True), ("Mute (Ctrl+Shift+M)", False),
    ("كتم الميكروفون", False), ("إلغاء كتم الميكروفون", True), ("إِلْغَاء كَتْم الميكروفون", True),
    ("Microfoon dempen", None)])
def test_button_names(name, muted):
    assert is_muted(name) is muted


def test_other_buttons_are_not_the_microphone():
    assert is_mic_button("Unmute mic")
    assert not is_mic_button("Mute notifications") and not is_mic_button("Microphone settings")


def out(device="spk", peak=0.2, muted=False, active=True):
    return TeamsSession(True, device, active, peak, muted)


MIC = TeamsSession(False, "mic", True)


def test_sound_passes_only_around_teams_speech():
    w = TeamsWatcher()
    for t in range(100):
        w.sound_reading([out(peak=0.2 if 40 <= t < 60 else 0.0)], t / 10)
    assert not w.hears_sound(9.0) and not w.hears_sound(7.5)
    assert w.hears_sound(4.0) and w.hears_sound(6.5)     # first word, and a pause between words


def test_first_word_passes_because_the_decision_waits():
    w = TeamsWatcher()
    w.sound_reading([out(peak=0)], 1.0)
    assert not w.hears_sound(1.0)
    w.sound_reading([out()], 1.1)
    assert w.hears_sound(1.05)


def test_muted_speaker_is_not_recorded():
    w = TeamsWatcher()
    w.sound_reading([out(muted=True)], 1.0)
    assert w.speaker_muted and not w.hears_sound(1.0)


def test_follows_teams_to_another_device_but_not_for_a_ringtone():
    w = TeamsWatcher()
    w.sound_reading([out("headset")], 1.0)
    w.sound_reading([out("headset", 0), out("laptop")], 1.5)
    assert w.speaker_id == "headset" and not w._sound[-1][1]
    w.sound_reading([out("headset", 0), out("laptop")], 4.0)
    assert w.speaker_id == "laptop"
    w.sound_reading([out("usb", 0)], 4.1)       # the old device is gone
    assert w.speaker_id == "usb"


def test_microphone_follows_the_button():
    w = TeamsWatcher()
    assert not w.hears_mic(0) and "Waiting" in w.problem
    w.sound_reading([MIC], 1.0)
    w.button_reading(["Mute mic"], 1.0)
    assert w.hears_mic(0.9) and w.problem == "" and "hears you" in w.status
    w.button_reading(["Unmute mic"], 1.3)
    assert w.hears_mic(1.0) and not w.hears_mic(1.1) and not w.hears_mic(5) and "does not hear" in w.status


def test_unreadable_button_closes_the_microphone_after_a_moment():
    w = TeamsWatcher()
    w.sound_reading([MIC], 1.0)
    w.button_reading(["Mute mic"], 1.0)
    w.button_reading([], 2.0)
    assert w.hears_mic(1.9)
    w.button_reading([], 5.0)
    assert not w.hears_mic(4.9) and "cannot see the mute button" in w.problem
    w.button_reading(["Microfoon dempen"], 6.0)
    assert not w.hears_mic(5.9) and "Microfoon dempen" in w.problem
    w.sound_reading([], 7.0)
    w.button_reading([], 7.0)
    assert not w.in_call and "Waiting" in w.problem and w.status == ""


# ---------------------------------------------------------------- together with the audio capture
@pytest.fixture
def call(sound, monkeypatch):  # noqa: F811
    monkeypatch.setattr(teams, "DELAY_S", 0.1)
    monkeypatch.setattr(teams, "HOLD_S", 0.1)
    monkeypatch.setattr(teams, "MUTE_POLL_S", 0.02)
    c = types.SimpleNamespace(sessions=[out("Laptop speaker"), TeamsSession(False, "Laptop mic", True)],
                              buttons=["Mute mic"], pc=sound)
    c.watcher = TeamsWatcher(lambda: types.SimpleNamespace(read=lambda: c.sessions),
                             lambda: types.SimpleNamespace(read=lambda: c.buttons))
    c.capture = AudioCapture("teams", watcher=c.watcher)
    return c


def _level(call, seconds=1.0):
    chunks, problem = _run(call.capture, seconds)
    return float(np.median(chunks[len(chunks) // 2:])), problem


def test_unmuted_records_both_sides(call):
    assert _level(call) == (pytest.approx(0.4, abs=0.01), "")


def test_muted_in_teams_records_only_the_others(call):
    call.buttons = ["Unmute mic"]
    assert _level(call) == (pytest.approx(0.3, abs=0.01), "")


def test_other_programs_are_not_recorded(call):
    call.sessions[0] = out("Laptop speaker", peak=0)      # the speaker plays 0.3, but it is not Teams
    assert _level(call)[0] == pytest.approx(0.1, abs=0.01)


def test_muted_microphone_is_not_called_broken(call, monkeypatch):
    monkeypatch.setattr("meeting_assistant.audio.SILENT_S", 0.3)
    call.buttons = ["Unmute mic"]
    assert _level(call)[1] == ""


def test_records_the_devices_teams_uses(call):
    call.pc.speakers.append(FakeDevice("Headset", 0.5, id="hs-out"))
    call.pc.mics.append(FakeDevice("Headset", 0.2, id="hs-in"))
    call.sessions = [out("hs-out"), TeamsSession(False, "hs-in", True)]
    assert _level(call)[0] == pytest.approx(0.7, abs=0.01)


def test_reader_that_fails_is_reported_and_retried(call):
    def broken():
        raise OSError("no access")
    call.watcher._open_buttons = broken
    level, problem = _level(call)
    assert level == pytest.approx(0.3, abs=0.01) and "no access" in problem
