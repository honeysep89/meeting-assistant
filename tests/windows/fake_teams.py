"""Stands in for Teams: the check runs it as ms-teams.exe. Reads commands from standard input."""
import subprocess
import sys
import threading
import time

import numpy as np
import soundcard as sc

SR = 48000
hz = 0.0
edge, page, profile = sys.argv[1:4]
window = subprocess.Popen([edge, f"--app={page}", f"--user-data-dir={profile}", "--no-first-run",
                           "--no-default-browser-check", "--window-size=700,500"]) if edge != "-" else None


def play():
    with sc.default_speaker().player(samplerate=SR, channels=1, blocksize=2048) as p:
        n = 0
        while True:
            t = np.arange(n, n + 2400) / SR
            p.play((0.3 * np.sin(2 * np.pi * hz * t) if hz else np.zeros(2400)).astype(np.float32))
            n += 2400


def listen():
    with sc.default_microphone().recorder(samplerate=SR, channels=1, blocksize=1024) as r:
        while True:
            r.record(numframes=4800)


threading.Thread(target=play, daemon=True).start()
if window:
    threading.Thread(target=listen, daemon=True).start()
print("ready", flush=True)
for line in sys.stdin:
    hz = float(line)
if window:
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(window.pid)], capture_output=True)
time.sleep(0.2)
