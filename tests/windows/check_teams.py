"""End-to-end check on real Windows with a sound device: python -m tests.windows.check_teams

A copy of python.exe named ms-teams.exe plays a tone and shows a WebView2 window with a mute button. The real
capture must follow it. Another program plays a different tone, like a video in the background.
"""
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from meeting_assistant.audio import TARGET_SR, AudioCapture, list_devices
from meeting_assistant.teams import is_mic_button

HERE = Path(__file__).resolve().parent
TEAMS_HZ, OTHER_HZ = 440, 1500
failures = []


def check(what, ok, detail=""):
    print("PASS" if ok else "FAIL", what, detail, flush=True)
    if not ok:
        failures.append(what)


def start(exe, *args):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    p = subprocess.Popen([str(exe), str(HERE / "fake_teams.py"), *args], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, env=env)
    assert p.stdout.readline().strip() == "ready"
    return p


def tell(p, command):
    p.stdin.write(command + "\n")
    p.stdin.flush()


def heard(cap):
    """Strength of both tones in what the app records during the next 1.5 seconds."""
    time.sleep(2.0)
    while not cap.chunks.empty():
        cap.chunks.get()
    time.sleep(1.5)
    x = np.concatenate([cap.chunks.get() for _ in range(cap.chunks.qsize())])
    spec = np.abs(np.fft.rfft(x)) * 2 / len(x)
    f = np.fft.rfftfreq(len(x), 1 / TARGET_SR)
    return [round(float(spec[abs(f - hz) < 5].max()), 4) for hz in (TEAMS_HZ, OTHER_HZ)]


def wait(cond, seconds=15):
    end = time.time() + seconds
    while time.time() < end and not cond():
        time.sleep(0.1)
    return cond()


def main():
    logging.basicConfig(level=logging.INFO)
    from meeting_assistant import teams_windows as tw
    base = Path(sys.base_prefix)
    fake_exe = base / "ms-teams.exe"
    shutil.copy(base / "python.exe", fake_exe)
    print(list_devices())      # like the app, which loads soundcard on its main thread
    other = start(sys.executable)
    tell(other, f"tone {OTHER_HZ}")
    plain = AudioCapture("system")
    plain.start()
    t, o = heard(plain)
    plain.stop()
    loopback = o > 0.01      # the virtual sound card of the GitHub runner gives silence here
    print("" if loopback else "NOT CHECKED: recording computer audio. This sound card returns silence for it.")

    cap = AudioCapture("teams")
    cap.start()
    time.sleep(2)
    check("waits for Teams", "Waiting" in cap.problem, cap.problem)
    teams = start(fake_exe, (HERE / "meeting.html").as_uri())
    cover = None
    try:
        w = cap.teams
        check("finds the call and the mute button", wait(lambda: w.in_call and w.mic_muted is False), cap.problem)
        check("finds the devices of Teams", bool(w.speaker_id and w.mic_id), f"{w.speaker_id} {w.mic_id}")
        t, o = heard(cap)
        check("live microphone is recorded", o > 0.01, f"teams {t} other {o}")   # the cable plays into the mic

        reader = tw.ButtonReader()
        t0 = time.time()
        for _ in range(10):
            names = reader.read()
        print(f"button names {names}, {(time.time() - t0) * 100:.0f} ms a reading")
        windows = reader._windows(tw.teams_pids())
        names = reader._names(windows, reader._buttons)
        check("search by name finds only the microphone", [n for n in names if is_mic_button(n)] == ["Mute mic"],
              str(names))
        tell(teams, "mute")
        check("mute is noticed", wait(lambda: w.mic_muted is True, 3))
        t, o = heard(cap)
        check("muted, another program plays: nothing recorded", t < 0.001 and o < 0.001, f"teams {t} other {o}")
        check("sound of another program is not let through", not w.hears_sound(time.monotonic()))
        tell(other, "tone 0")
        tell(teams, f"tone {TEAMS_HZ}")
        t, o = heard(cap)
        print("Teams sessions:", tw.SoundReader().read())
        check("sound of Teams is let through", w.hears_sound(time.monotonic()))
        if loopback:
            check("muted, Teams plays: recorded", t > 0.01, f"teams {t} other {o}")

        cover = subprocess.Popen([sys.executable, "-c", "import tkinter as t; r = t.Tk(); r.state('zoomed'); "
                                  "r.attributes('-topmost', True); r.mainloop()"])
        time.sleep(3)
        tell(teams, "mute")
        check("unmute noticed behind another window", wait(lambda: w.mic_muted is False, 5), str(reader.read()))
        cover.kill()
        tell(teams, "minimise")
        time.sleep(3)
        tell(teams, "mute")
        time.sleep(4)
        check("minimised: microphone off, with a warning", w.mic_muted is None and "Open the Teams" in cap.problem)
        tell(teams, "restore")
        check("mute right again after restoring", wait(lambda: w.mic_muted is True, 5), str(reader.read()))
        tell(teams, "quit")
        check("end of the call is noticed", wait(lambda: "Waiting" in cap.problem, 8), cap.problem)
    finally:
        for p in (teams, other, *([cover] if cover else [])):
            p.kill()
        cap.stop()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
