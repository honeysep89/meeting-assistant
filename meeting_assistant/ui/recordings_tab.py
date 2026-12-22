"""Recordings tab: past meetings with their sound, and an Analyze button for each."""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox, QProgressBar, QPushButton,
    QSlider, QSpinBox, QSplitter, QTextBrowser, QVBoxLayout, QWidget,
)

from .. import APP_NAME
from ..analysis import Analyzer, Cancelled, Denoiser, as_float, download_models, missing_models
from ..audio import TARGET_SR, RecordingPlayer
from ..export import safe_filename
from ..minutes import MinutesWriter, OllamaError, fmt_time
from ..recording import Recording, recording_path
from .widgets import minutes_html, transcript_html

log = logging.getLogger(__name__)


class _Bridge(QObject):
    """Carries events from worker threads to the UI thread."""
    progress = Signal(str, int)
    analysed = Signal(int)              # the text is ready, the summary follows
    finished = Signal(int, str)         # meeting, problem with the summary (empty when none)
    failed = Signal(str)
    player_error = Signal(str)


class RecordingsTab(QWidget):
    status = Signal(str)
    active_changed = Signal(bool)       # an analysis is running

    def __init__(self, settings, models, store, busy, export, edit_speakers, parent=None):
        """``busy()``: a meeting or conversation is running. ``export(meeting id, format)`` and
        ``edit_speakers(meeting id)`` are shared with the History tab."""
        super().__init__(parent)
        self.settings, self.models, self.store = settings, models, store
        self.busy, self.edit_speakers = busy, edit_speakers
        self.analyzer: Analyzer | None = None
        self.meeting_id: int | None = None
        self.recording: Recording | None = None
        self._denoiser: Denoiser | None = None
        self.player: RecordingPlayer | None = None

        split = QSplitter(Qt.Horizontal)
        QVBoxLayout(self).addWidget(split)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.addWidget(QLabel("<b>Meetings with a recording</b>"))
        self.list = QListWidget()
        self.list.currentItemChanged.connect(self._selected)
        lv.addWidget(self.list)
        split.addWidget(left)

        right = QWidget()
        v = QVBoxLayout(right)
        row = QHBoxLayout()
        self.play_btn = QPushButton("▶ Play")
        self.play_btn.clicked.connect(self.toggle_play)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.sliderReleased.connect(self._jump)
        self.time = QLabel("00:00:00 / 00:00:00")
        self.clean = QCheckBox("Reduce background noise")
        self.clean.setToolTip("Removes fans, air conditioning and hum while you listen. The saved recording is not changed.")
        self.save_btn = QPushButton("Save audio…")
        self.save_btn.setToolTip("Save the sound as a normal WAV file. That copy is not encrypted.")
        self.save_btn.clicked.connect(self.save_audio)
        self.delete_btn = QPushButton("Delete audio")
        self.delete_btn.clicked.connect(self.delete_audio)
        for w in (self.play_btn, self.slider, self.time, self.clean, self.save_btn, self.delete_btn):
            row.addWidget(w)
        row.setStretch(1, 1)
        v.addLayout(row)

        row = QHBoxLayout()
        self.analyze_btn = QPushButton("🔍 Analyze")
        self.analyze_btn.setStyleSheet("QPushButton{background:#1F4E79;color:white;font-weight:bold;padding:8px 20px;}"
                                       "QPushButton:disabled{background:#9AA7B4;}")
        self.analyze_btn.clicked.connect(self.analyze)
        self.people = QSpinBox(minimum=0, maximum=30)
        self.people.setSpecialValueText("Auto")
        self.people.setToolTip("How many people spoke in this meeting. Leave on Auto if you are not sure.")
        self.clean_first = QCheckBox("Remove noise first")
        self.clean_first.setToolTip("For recordings with loud fans, air conditioning or hum. Leave it off for normal "
                                    "recordings: the app usually understands the original sound a little better.")
        self.bar = QProgressBar(maximum=100, visible=False)
        self.cancel_btn = QPushButton("Cancel", visible=False)
        self.cancel_btn.clicked.connect(self.cancel)
        self.speakers_btn = QPushButton("Speakers…")
        self.speakers_btn.clicked.connect(self._edit_speakers)
        self.export_btns = []
        for w in (self.analyze_btn, QLabel("People"), self.people, self.clean_first, self.bar, self.cancel_btn):
            row.addWidget(w)
        row.addStretch(1)
        row.addWidget(self.speakers_btn)
        for text, fmt in (("Word", "docx"), ("PDF", "pdf"), ("Excel", "xlsx")):
            b = QPushButton(f"Export {text}")
            b.clicked.connect(lambda _=False, f=fmt: export(self.analysis_id, f))
            self.export_btns.append(b)
            row.addWidget(b)
        v.addLayout(row)
        self.view = QTextBrowser()
        self.view.setOpenLinks(False)
        v.addWidget(self.view, 1)
        split.addWidget(right)
        split.setSizes([330, 950])

        b = self.bridge = _Bridge()
        b.progress.connect(self._progress)
        b.analysed.connect(lambda mid: self.refresh())
        b.finished.connect(self._finished)
        b.failed.connect(self._failed)
        b.player_error.connect(self.status)
        self._update_buttons()

    # ------------------------------------------------------------------ list
    @property
    def analysis_id(self) -> int | None:
        return self.store.analysis_of(self.meeting_id) if self.meeting_id is not None else None

    def refresh(self) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        current = None
        for m in self.store.list_meetings():
            path = recording_path(m["id"])
            if not path.exists() or (not m["ended_at"] and self.busy()):      # still being recorded
                continue
            done = "  ·  ✓ analysed" if self.store.analysis_of(m["id"]) else ""
            it = QListWidgetItem(f"{m['title']}\n{m['started_at'].replace('T', ' ')[:16]}  ·  "
                                 f"{path.stat().st_size / 1e6:.0f} MB{done}")
            it.setData(Qt.UserRole, m["id"])
            self.list.addItem(it)
            if m["id"] == self.meeting_id:
                current = it
        self.list.blockSignals(False)
        if current:
            self.list.setCurrentItem(current)
        elif self.list.count():
            self.list.setCurrentRow(0)
        else:
            self._selected(None)
        self.show_result()

    def _selected(self, it: QListWidgetItem | None, _prev=None) -> None:
        mid = it.data(Qt.UserRole) if it else None
        if mid != self.meeting_id or it is None:
            self.stop_playing()
            self.meeting_id, self.recording = mid, None
            if mid is not None:
                try:
                    self.recording = Recording(recording_path(mid), self.store.key)
                except (OSError, ValueError) as e:
                    self.status.emit(str(e))
            self.player = RecordingPlayer(self._read, self.bridge.player_error.emit) if self.recording else None
            self.slider.setRange(0, self.recording.samples if self.recording else 0)
            self.slider.setValue(0)
            self._show_time(0)
        self.show_result()

    def show_result(self) -> None:
        aid = self.analysis_id
        if self.meeting_id is None:
            self.view.setHtml("<p style='color:#666;'>No recordings yet. The sound of your next meeting is saved here "
                              "automatically. You can turn this off in Settings.</p>")
        elif aid is None:
            self.view.setHtml("<h3>Not analysed yet</h3><p>Press <b>Analyze</b>. The app listens to the recording again, "
                              "finds out how many people spoke, and writes a summary with the tasks of each person. "
                              "This works offline and can take a while for a long meeting.</p>")
        else:
            m = self.store.get_meeting(aid)
            self.view.setHtml(minutes_html(m, "The summary could not be written. Press Analyze to try again.")
                              + "<hr/>" + transcript_html(m))
        self._update_buttons()

    def _update_buttons(self) -> None:
        running, has = self.analyzer is not None, self.recording is not None
        for b in (self.play_btn, self.slider, self.save_btn):
            b.setEnabled(has)
        self.delete_btn.setEnabled(has and not running)
        self.analyze_btn.setEnabled(has and not running)
        self.analyze_btn.setText("🔍 Analyze again" if self.analysis_id else "🔍 Analyze")
        for b in (self.speakers_btn, *self.export_btns):
            b.setEnabled(self.analysis_id is not None and not running)
        self.bar.setVisible(running)
        self.cancel_btn.setVisible(running)

    def _edit_speakers(self) -> None:
        self.edit_speakers(self.analysis_id)
        self.show_result()

    # ------------------------------------------------------------------ listening
    def _read(self, start: int, count: int) -> np.ndarray:
        rec = self.recording
        if rec is None:
            return np.zeros(0, np.float32)
        audio = as_float(rec.read(start, count))
        if self.clean.isChecked() and len(audio):
            if self._denoiser is None:
                if missing_models():
                    download_models(self.status.emit)
                self._denoiser = Denoiser()
            k = min(start, Denoiser.CONTEXT)
            audio = self._denoiser.clean(audio, as_float(rec.read(start - k, k)) if k else None)
        return audio

    def toggle_play(self) -> None:
        if not self.player:
            return
        if self.player.playing:
            self.player.pause()
        elif self.busy():
            QMessageBox.information(self, APP_NAME, "Stop the live meeting or conversation first.")
        else:
            at_end = self.player.position >= self.recording.samples
            self.player.play(0 if at_end else self.player.position)

    def stop_playing(self) -> None:
        if self.player:
            self.player.pause()

    def _jump(self) -> None:
        if self.player:
            if self.player.playing:
                self.player.play(self.slider.value())
            else:
                self.player.position = self.slider.value()
                self._show_time(self.slider.value())

    def _show_time(self, pos: int) -> None:
        total = self.recording.seconds if self.recording else 0
        self.time.setText(f"{fmt_time(pos / TARGET_SR)} / {fmt_time(total)}")

    def tick(self) -> None:
        playing = bool(self.player and self.player.playing)
        self.play_btn.setText("⏸ Pause" if playing else "▶ Play")
        if playing and not self.slider.isSliderDown():
            self.slider.setValue(self.player.position)
            self._show_time(self.player.position)

    def save_audio(self) -> None:
        m = self.store.get_meeting(self.meeting_id)
        path, _ = QFileDialog.getSaveFileName(self, "Save audio", str(
            Path.home() / "Documents" / f"{safe_filename(m.title)}.wav"), "Sound (*.wav)")
        if not path:
            return
        try:
            self.recording.save_wav(Path(path))
            self.status.emit(f"Saved {path}")
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, APP_NAME, f"The audio could not be saved: {e}")

    def delete_audio(self) -> None:
        if QMessageBox.question(self, APP_NAME, "Delete this audio recording permanently?\n\nThe transcript and minutes "
                                "in History are kept. The analysis on this page is deleted with it.") != QMessageBox.Yes:
            return
        self.stop_playing()
        self.recording = None
        self.store.delete_recording(self.meeting_id)
        self.meeting_id = None
        self.refresh()

    # ------------------------------------------------------------------ analysis
    def analyze(self) -> None:
        if self.busy():
            QMessageBox.information(self, APP_NAME, "Stop the live meeting or conversation first.")
            return
        self.stop_playing()
        mid, people, clean, b = self.meeting_id, self.people.value(), self.clean_first.isChecked(), self.bridge
        analyzer = self.analyzer = Analyzer(self.settings, self.models, self.store)
        self._progress("Starting…", 0)
        self._update_buttons()
        self.active_changed.emit(True)

        def run():
            try:
                aid = analyzer.run(mid, people, clean, b.progress.emit)
                b.analysed.emit(mid)
                self.models.release()   # free GPU memory for the language model
                problem = ""
                try:
                    b.progress.emit("Writing the summary and tasks…", 86)
                    minutes = MinutesWriter(self.settings).write(self.store.get_meeting(aid),
                                                                 lambda s: b.progress.emit(s, 90))
                    self.store.set_minutes(aid, minutes)
                except OllamaError as e:
                    problem = str(e)
                b.finished.emit(mid, problem)
            except Cancelled:
                b.failed.emit("")
            except Exception as e:
                log.exception("analysis failed")
                b.failed.emit(str(e) or type(e).__name__)
        threading.Thread(target=run, daemon=True, name="analysis").start()

    def cancel(self) -> None:
        if self.analyzer:
            self.analyzer.cancel.set()
            self.bar.setFormat("Stopping…")

    def _progress(self, text: str, percent: int) -> None:
        self.bar.setFormat(text)
        self.bar.setMinimumWidth(380)
        self.bar.setValue(percent)

    def _end(self) -> None:
        self.analyzer = None
        self.active_changed.emit(False)
        self.refresh()

    def _finished(self, mid: int, problem: str) -> None:
        self._end()
        self.status.emit("Analysis ready")
        if problem:
            QMessageBox.warning(self, APP_NAME, f"The recording was analysed, but the summary could not be written:\n\n{problem}")

    def _failed(self, msg: str) -> None:
        self._end()
        self.status.emit("Analysis stopped" if not msg else "Analysis failed")
        if msg:
            QMessageBox.warning(self, APP_NAME, f"The recording could not be analysed:\n\n{msg}")
