"""Conversation tab: two-way voice translation with one large text pane for each person."""
from __future__ import annotations

import logging
import threading
from html import escape

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QProgressBar,
    QPushButton, QSplitter, QTextBrowser, QVBoxLayout, QWidget,
)

from .. import APP_NAME
from ..audio import list_devices
from ..config import LANGUAGES
from ..conversation import ME, THEM, ConversationSession, Turn
from ..voice import download_voices, missing_voices
from .widgets import ProblemBanner

log = logging.getLogger(__name__)

STATES = {
    "idle": ("Press Start, then talk. The app hears which language is spoken.", "#666"),
    "listening": ("● Listening", "#2E7D32"),
    "hearing": ("● Hearing you…", "#1565C0"),
    "translating": ("⏳ Translating…", "#B26A00"),
    "speaking": ("🔊 Speaking the translation", "#6A1B9A"),
}
VOICES = [("Female", "female"), ("Male", "male")]


class _Bridge(QObject):
    """Carries events from worker threads to the UI thread."""
    turn = Signal(object)
    voice = Signal(int, float)
    state = Signal(str)
    started = Signal()
    failed = Signal(str)
    stopped = Signal()
    voices_ready = Signal()
    voices_failed = Signal(str)


class ConversationTab(QWidget):
    status = Signal(str)
    active_changed = Signal(bool)

    def __init__(self, settings, models, store, meeting_running, parent=None):
        super().__init__(parent)
        self.settings, self.models, self.store = settings, models, store
        self.meeting_running = meeting_running      # () -> bool
        self.session: ConversationSession | None = None
        self.turns: list[Turn] = []
        self.bridge = b = _Bridge()
        self._build()
        b.turn.connect(self.on_turn)
        b.voice.connect(self.on_voice)
        b.state.connect(self.show_state)
        b.started.connect(self.on_started)
        b.failed.connect(self.on_failed)
        b.stopped.connect(self.on_stopped)
        b.voices_ready.connect(self.on_voices_ready)
        b.voices_failed.connect(self.on_voices_failed)
        self.show_state("idle")

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        s = self.settings
        v = QVBoxLayout(self)
        top = QHBoxLayout()
        self.start_btn = QPushButton("● Start conversation")
        self.start_btn.setStyleSheet("QPushButton{background:#2E7D32;color:white;font-weight:bold;padding:8px 16px;}")
        self.start_btn.clicked.connect(self.toggle)
        top.addWidget(self.start_btn)
        self.hear = QComboBox()
        for code in ("en", "ur"):
            self.hear.addItem(LANGUAGES[code]["name"], code)
        self.hear.setCurrentIndex(max(0, self.hear.findData(s.conv_hear)))
        self.hear.setToolTip("The other person's Arabic is spoken to you in this language. You can change it any time.")
        self.hear.currentIndexChanged.connect(lambda: self._set("conv_hear", self.hear.currentData()))
        top.addWidget(QLabel("I want to hear"))
        top.addWidget(self.hear)
        top.addSpacing(16)
        top.addWidget(QLabel("Who is talking"))
        self.who = QButtonGroup(self)
        for text, key, tip in (("Auto", 0, "Decide from the language that is spoken."),
                               ("Me", ME, "Only listen for English and Urdu."),
                               ("Other person", THEM, "Only listen for Arabic.")):
            btn = QPushButton(text, checkable=True, checked=key == 0)
            btn.setToolTip(tip)
            btn.setStyleSheet("QPushButton:checked{background:#1F4E79;color:white;font-weight:bold;}")
            self.who.addButton(btn, key)
            top.addWidget(btn)
        self.who.idClicked.connect(self._who_changed)
        top.addSpacing(16)
        self.stop_voice_btn = QPushButton("Stop voice (Esc)", enabled=False)
        self.stop_voice_btn.clicked.connect(self.stop_voice)
        top.addWidget(self.stop_voice_btn)
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self.stop_voice,
                  context=Qt.WidgetWithChildrenShortcut)
        top.addStretch(1)
        self.level = QProgressBar(maximum=100, textVisible=False)
        self.level.setFixedWidth(120)
        top.addWidget(QLabel("Level"))
        top.addWidget(self.level)
        v.addLayout(top)

        self.state = QLabel()
        self.state.setFont(QFont("Segoe UI", 13, QFont.Bold))
        v.addWidget(self.state)
        self.banner = ProblemBanner()
        v.addWidget(self.banner)

        split = QSplitter(Qt.Horizontal)
        self.my_view, self.their_view = QTextBrowser(), QTextBrowser()
        for title, view, rtl in (("Me", self.my_view, False), ("الطرف الآخر", self.their_view, True)):
            box = QWidget()
            bv = QVBoxLayout(box)
            head = QLabel(f"<b>{title}</b>")
            head.setAlignment((Qt.AlignRight if rtl else Qt.AlignLeft) | Qt.AlignAbsolute)
            bv.addWidget(head)
            view.setOpenLinks(False)
            bv.addWidget(view)
            split.addWidget(box)
        split.setSizes([640, 640])
        v.addWidget(split, 1)

        g = QGroupBox("Microphone, speakers and voices")
        row = QHBoxLayout(g)
        self.mic, self.my_out, self.their_out = QComboBox(), QComboBox(), QComboBox()
        left, right = QFormLayout(), QFormLayout()
        left.addRow("Microphone", self.mic)
        left.addRow("I hear on", self.my_out)
        left.addRow("Other person hears on", self.their_out)
        for box, key in ((self.mic, "conv_mic"), (self.my_out, "conv_my_output"), (self.their_out, "conv_their_output")):
            box.setMinimumWidth(260)
            box.currentIndexChanged.connect(lambda _=0, b=box, k=key: self._set(k, b.currentData()))
        self.my_voice, self.their_voice = QComboBox(), QComboBox()
        for box, key in ((self.my_voice, "conv_my_voice"), (self.their_voice, "conv_their_voice")):
            for text, code in VOICES:
                box.addItem(text, code)
            box.setCurrentIndex(max(0, box.findData(getattr(s, key))))
            box.currentIndexChanged.connect(lambda _=0, b=box, k=key: self._set(k, b.currentData()))
        self.my_voice.setToolTip("For English. Urdu has one male voice.")
        right.addRow("English voice", self.my_voice)
        right.addRow("Arabic voice", self.their_voice)
        self.pause_mic = QCheckBox("Pause the microphone while a translation plays")
        self.pause_mic.setChecked(s.conv_pause_mic)
        self.pause_mic.setToolTip("Keep this on with loudspeakers. Turn it off only if both people use headphones "
                                  "or a speakerphone with echo cancellation.")
        self.pause_mic.toggled.connect(lambda on: self._set("conv_pause_mic", on))
        self.keep = QCheckBox("Keep the text in History")
        self.keep.setChecked(s.conv_save)
        self.keep.toggled.connect(lambda on: self._set("conv_save", on))
        checks = QVBoxLayout()
        checks.addWidget(self.pause_mic)
        checks.addWidget(self.keep)
        refresh = QPushButton("↻ Refresh devices")
        refresh.clicked.connect(self.refresh_devices)
        checks.addWidget(refresh, 0, Qt.AlignLeft)
        for lay in (left, right, checks):
            row.addLayout(lay)
        row.addStretch(1)
        v.addWidget(g)
        self.refresh_devices()

    def _set(self, key: str, value) -> None:
        setattr(self.settings, key, value)      # a running conversation picks this up for the next sentence
        self.settings.save()

    def refresh_devices(self) -> None:
        devs = list_devices()
        for box, names, key in ((self.mic, devs["mics"], "conv_mic"), (self.my_out, devs["speakers"], "conv_my_output"),
                                (self.their_out, devs["speakers"], "conv_their_output")):
            saved = getattr(self.settings, key)
            box.blockSignals(True)
            box.clear()
            box.addItem("Windows default", "")
            for n in names:
                box.addItem(n, n)
            if saved and box.findData(saved) < 0:
                box.addItem(f"{saved} (not connected)", saved)
            box.setCurrentIndex(max(0, box.findData(saved)))
            box.blockSignals(False)

    # ------------------------------------------------------------------ start / stop
    def toggle(self) -> None:
        if self.session:
            self.stop()
        elif self.meeting_running():
            QMessageBox.information(self, APP_NAME, "Stop the live meeting first.")
        elif missing_voices():
            self._offer_download()
        else:
            self.start()

    def _offer_download(self) -> None:
        if QMessageBox.question(self, APP_NAME, "The Arabic, English and Urdu voices are needed once "
                                "(about 200 MB, with internet). Download them now?") != QMessageBox.Yes:
            return
        self.start_btn.setEnabled(False)
        self.start_btn.setText("Downloading voices…")
        b = self.bridge

        def run():
            try:
                download_voices(self.status.emit)
                b.voices_ready.emit()
            except Exception as e:
                log.exception("voice download failed")
                b.voices_failed.emit(str(e))
        threading.Thread(target=run, daemon=True).start()

    def on_voices_ready(self) -> None:
        self.status.emit("Voices downloaded. Conversations now work offline.")
        self._reset_start()

    def on_voices_failed(self, msg: str) -> None:
        self._reset_start()
        QMessageBox.warning(self, APP_NAME, f"The voices could not be downloaded:\n\n{msg}")

    def _reset_start(self) -> None:
        self.start_btn.setEnabled(True)
        self.start_btn.setText("● Start conversation")

    def start(self) -> None:
        self.turns.clear()
        self.my_view.clear()
        self.their_view.clear()
        self.start_btn.setEnabled(False)
        self.start_btn.setText("Loading models…")
        b = self.bridge
        self.session = sess = ConversationSession(
            self.settings, self.models, self.store, on_turn=b.turn.emit, on_voice=b.voice.emit,
            on_state=b.state.emit, on_status=self.status.emit)
        self._who_changed(self.who.checkedId())
        self.active_changed.emit(True)

        def run():
            try:
                sess.start()
                b.started.emit()
            except Exception as e:
                log.exception("conversation start failed")
                b.failed.emit(str(e))
        threading.Thread(target=run, daemon=True).start()

    def on_started(self) -> None:
        self.start_btn.setEnabled(True)
        self.start_btn.setText("■ Stop conversation")
        self.mic.setEnabled(False)
        self.stop_voice_btn.setEnabled(True)

    def on_failed(self, msg: str) -> None:
        self._ended()
        QMessageBox.critical(self, APP_NAME, f"Could not start the conversation:\n\n{msg}")

    def stop(self) -> None:
        sess = self.session
        self.start_btn.setEnabled(False)
        self.start_btn.setText("Finishing…")

        def run():
            sess.stop()
            self.bridge.stopped.emit()
        threading.Thread(target=run, daemon=True).start()

    def on_stopped(self) -> None:
        self._ended()

    def _ended(self) -> None:
        self.session = None
        self._reset_start()
        self.mic.setEnabled(True)
        self.stop_voice_btn.setEnabled(False)
        self.level.setValue(0)
        self.show_state("idle")
        self.active_changed.emit(False)

    def stop_voice(self) -> None:
        if self.session:
            self.session.stop_voice()

    def _who_changed(self, key: int) -> None:
        if self.session:
            self.session.who = key or None

    # ------------------------------------------------------------------ live updates
    def tick(self) -> None:
        self.banner.show_problem(self.session.problem if self.session else "")
        if self.session and self.session.capture:
            self.level.setValue(min(100, int(self.session.level * 400)))

    def show_state(self, state: str) -> None:
        text, color = STATES[state]
        self.state.setText(text)
        self.state.setStyleSheet(f"color:{color};")

    def on_turn(self, t: Turn) -> None:
        self.turns.append(t)
        mine, theirs = (t.text, t.translation) if t.side == ME else (t.translation, t.text)
        my_lang = t.lang if t.side == ME else t.target
        self._append(self.my_view, mine, my_lang, spoke=t.side == ME)
        self._append(self.their_view, theirs, "ar", spoke=t.side == THEM)

    @staticmethod
    def _append(view: QTextBrowser, text: str, lang: str, spoke: bool) -> None:
        rtl = LANGUAGES[lang]["rtl"]
        style = "color:#777;font-size:17px;" if spoke else "color:#0D47A1;font-size:23px;font-weight:bold;"
        view.append(f'<table width="100%" cellpadding="6"><tr><td><p dir="{"rtl" if rtl else "ltr"}" '
                    f'align="{"right" if rtl else "left"}" style="margin:0;{style}">{escape(text)}</p></td></tr></table>')
        view.verticalScrollBar().setValue(view.verticalScrollBar().maximum())

    def on_voice(self, _idx: int, seconds: float) -> None:
        self.status.emit(f"Translation started {seconds + self.settings.conv_silence_s:.1f} s after the last word")
