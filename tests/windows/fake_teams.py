"""Stands in for Teams: the check runs it as ms-teams.exe, with its meeting in WebView2 like the real one.
Reads commands from standard input: "tone 440", "mute" (as with a shortcut), "minimise", "restore", "quit"."""
import os
import sys
import threading

import numpy as np
import soundcard as sc

SR = 48000
hz = 0.0
page = sys.argv[1] if len(sys.argv) > 1 else ""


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


def commands(window=None):
    global hz
    print("ready", flush=True)
    for line in sys.stdin:
        name, _, value = line.strip().partition(" ")
        if name == "tone":
            hz = float(value)
        elif name == "mute":
            window.evaluate_js("document.getElementById('microphone-button').click()")
        elif name == "minimise":
            window.minimize()
        elif name == "restore":
            window.restore()
        else:
            break
    os._exit(0)


threading.Thread(target=play, daemon=True).start()
if page:
    import webview
    threading.Thread(target=listen, daemon=True).start()
    w = webview.create_window("Meeting", page, width=700, height=500)
    webview.start(commands, w)
else:
    commands()
