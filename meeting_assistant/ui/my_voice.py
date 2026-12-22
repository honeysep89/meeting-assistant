"""Teaches the app the user's own voice: a name and 20 seconds of talking."""
from __future__ import annotations

import logging
import queue
import threading

import numpy as np
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QProgressBar, QPushButton, QVBoxLayout

from ..audio import TARGET_SR, AudioCapture
from ..speakers import voiceprint
from .widgets import ProblemBanner

log = logging.getLogger(__name__)

SECONDS = 20
SAMPLE = ("Good morning everyone. Today I want to talk about the project, the plan for next week, and what each of us "
          "has to finish before the end of the month.")
SAMPLE_UR = ("السلام علیکم۔ آج میں آپ کو پروجیکٹ کے بارے میں بتاؤں گا، اگلے ہفتے کا پلان کیا ہے، اور مہینے کے آخر تک "
             "ہم میں سے ہر ایک کو کیا کام مکمل کرنا ہے۔")


class MyVoiceDialog(QDialog):
    finished_print = Signal(object, str)    # voiceprint | None, error text

    def __init__(self, settings, store, parent=None):
        super().__init__(parent)
        self.settings, self.store = settings, store
        self.capture: AudioCapture | None = None
        self._parts: list[np.ndarray] = []
        self.setWindowTitle("My voice")
        self.setMinimumWidth(560)
        v = QVBoxLayout(self)
        f = QFormLayout()
        self.name = QLineEdit(settings.my_name, placeholderText="Your name, as it should appear in the minutes")
        self.others = QLineEdit(settings.my_other_names, placeholderText="e.g. Ali, علي, Abu Ahmed, أبو أحمد")
        self.others.setToolTip("Other ways people call you in meetings, separated by commas. "
                               "The app uses them to find the tasks people give you.")
        f.addRow("My name", self.name)
        f.addRow("People also call me", self.others)
        v.addLayout(f)
        text = QLabel(f"Press Record and talk normally for {SECONDS} seconds in a quiet place, with the microphone you use "
                      "in meetings. Any language is fine. You can read this aloud, more than once:")
        text.setWordWrap(True)
        v.addWidget(text)
        for s, align in ((SAMPLE, "left"), (SAMPLE_UR, "right")):
            lab = QLabel(f'<p align="{align}" dir="{"rtl" if align == "right" else "ltr"}">{s}</p>')
            lab.setWordWrap(True)
            lab.setStyleSheet("background:#F3F7FB;color:#1F2D3A;padding:8px;font-size:15px;")
            v.addWidget(lab)
        self.banner = ProblemBanner()
        v.addWidget(self.banner)
        self.level = QProgressBar(maximum=100, textVisible=False)
        self.bar = QProgressBar(maximum=SECONDS, format="%v of %m seconds")
        v.addWidget(self.level)
        v.addWidget(self.bar)
        self.state = QLabel("")
        self.state.setWordWrap(True)
        v.addWidget(self.state)
        row = QHBoxLayout()
        self.record_btn = QPushButton("● Record my voice")
        self.record_btn.setStyleSheet("QPushButton{background:#C62828;color:white;font-weight:bold;padding:8px 16px;}")
        self.record_btn.clicked.connect(self.toggle)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.close)
        row.addWidget(self.record_btn)
        row.addStretch(1)
        row.addWidget(self.close_btn)
        v.addLayout(row)
        self.timer = QTimer(self, interval=100, timeout=self._tick)
        self.finished_print.connect(self._done)
        if settings.my_name in store.known_voices():
            self.state.setText("✓ The app knows your voice. Record again if it is not recognised well.")

    def save_names(self) -> bool:
        name = self.name.text().strip()
        if not name:
            self.state.setText("Please type your name first.")
            self.name.setFocus()
            return False
        if self.settings.my_name and self.settings.my_name != name:
            self.store.rename_voice(self.settings.my_name, name)
        self.settings.my_name, self.settings.my_other_names = name, self.others.text().strip()
        self.settings.save()
        return True

    def toggle(self) -> None:
        if self.capture:
            return self._finish()
        if not self.save_names():
            return
        self._parts = []
        self.capture = AudioCapture("mic", self.settings.mic_device)
        self.capture.start()
        self.record_btn.setText("■ Stop")
        self.state.setText("● Recording. Please talk…")
        self.timer.start()

    def _tick(self) -> None:
        if not self.capture:
            return
        try:
            while True:
                self._parts.append(self.capture.chunks.get_nowait())
        except queue.Empty:
            pass
        s = sum(len(p) for p in self._parts) / TARGET_SR
        self.level.setValue(min(100, int(self.capture.level * 400)))
        self.bar.setValue(min(SECONDS, int(s)))
        self.banner.show_problem(self.capture.problem)
        if s >= SECONDS:
            self._finish()

    def _finish(self) -> None:
        self.timer.stop()
        cap, self.capture = self.capture, None
        cap.stop()
        self.level.setValue(0)
        self.record_btn.setEnabled(False)
        self.record_btn.setText("● Record my voice")
        self.state.setText("Learning your voice…")
        audio = np.concatenate(self._parts) if self._parts else np.zeros(0, np.float32)

        def run():
            try:
                self.finished_print.emit(voiceprint(audio), "")
            except ValueError as e:
                self.finished_print.emit(None, str(e))
            except Exception as e:
                log.exception("voiceprint failed")
                self.finished_print.emit(None, f"This did not work: {e}")
        threading.Thread(target=run, daemon=True).start()

    def _done(self, emb, error: str) -> None:
        self.record_btn.setEnabled(True)
        if emb is None:
            self.state.setText(f"✗ {error}")
            return
        self.store.replace_voice(self.settings.my_name, emb)
        self.state.setText("✓ Done. From now on your lines are marked as yours in every meeting.")

    def done(self, result: int) -> None:
        self.timer.stop()
        if self.capture:
            self.capture.stop()
            self.capture = None
        if self.name.text().strip():
            self.save_names()
        super().done(result)
