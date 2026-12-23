"""Main window."""
from __future__ import annotations

import logging
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QIcon
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QSplitter, QTabWidget,
    QTextBrowser, QVBoxLayout, QWidget,
)

from . import APP_NAME, __version__
from .audio import list_devices, play_clip
from .config import LANGUAGES, Settings, app_home
from .export import export_docx, export_pdf, export_xlsx, safe_filename
from .minutes import MinutesWriter, OllamaError
from .pipeline import MeetingSession, Models
from .storage import Segment, Store
from .ui.conversation_tab import ConversationTab
from .ui.my_voice import MyVoiceDialog
from .ui.recordings_tab import RecordingsTab
from .ui.widgets import ProblemBanner, SubtitleOverlay, minutes_html, segment_html, speaker_color, transcript_html
from .vocab import save_user_vocabulary, user_vocabulary
from . import outlook, packages, updater

log = logging.getLogger(__name__)

SOURCES = [
    ("Physical meeting (microphone)", "mic"),
    ("Microsoft Teams only (follows the Teams mute button)", "teams"),
    ("Teams / Zoom (computer audio + my microphone)", "both"),
    ("Teams / Zoom (computer audio only)", "system"),
]


class Bridge(QObject):
    """Carries events from worker threads to the UI thread."""
    segment = Signal(object, str)
    speakers = Signal(object)
    status = Signal(str)
    started = Signal(int)
    start_failed = Signal(str)
    stopped = Signal(int)
    minutes_done = Signal(int, object)
    minutes_failed = Signal(int, str)
    update_found = Signal(object, bool)      # ReleaseInfo | None, user asked
    update_failed = Signal(str, bool)
    update_progress = Signal(int, int)
    update_ready = Signal(object, str)       # staged folder, version
    repaired = Signal(str)                   # error text, empty when it worked
    calendar_loaded = Signal(object, bool)   # list[CalendarMeeting], user asked


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = Settings.load()
        self.store = Store()
        self.models = Models()
        self.session: MeetingSession | None = None
        self.bridge = Bridge()
        self.overlay: SubtitleOverlay | None = None
        self.current_meeting_id: int | None = None
        self.t_start = 0.0
        self.segment_count = 0
        self.speaker_lines: dict[int, int] = {}

        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.resize(1280, 820)
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.live_tab = self._build_live()
        self.conversation = ConversationTab(self.settings, self.models, self.store,
                                            meeting_running=lambda: self.session is not None or self._analysing())
        self.history_tab = self._build_history()
        self.recordings = RecordingsTab(self.settings, self.models, self.store,
                                        busy=lambda: bool(self.session or self.conversation.session),
                                        export=self.export_meeting, edit_speakers=self.edit_speakers)
        self.settings_tab = self._build_settings()
        self.tabs.addTab(self.live_tab, "Live meeting")
        self.tabs.addTab(self.conversation, "Conversation")
        self.tabs.addTab(self.history_tab, "History")
        self.tabs.addTab(self.recordings, "Recordings")
        self.tabs.addTab(self.settings_tab, "Settings")
        self.tabs.currentChanged.connect(self._tab_changed)
        self.statusBar().showMessage("Ready")
        self.conversation.status.connect(self.statusBar().showMessage)
        self.conversation.active_changed.connect(lambda on: self.start_btn.setEnabled(not on))

        self.recordings.status.connect(self.statusBar().showMessage)
        self.recordings.active_changed.connect(self._analysis_changed)

        b = self.bridge
        b.segment.connect(self.on_segment)
        b.speakers.connect(self.on_speakers)
        b.status.connect(self.statusBar().showMessage)
        b.started.connect(self.on_started)
        b.start_failed.connect(self.on_start_failed)
        b.stopped.connect(self.on_stopped)
        b.minutes_done.connect(self.on_minutes_done)
        b.minutes_failed.connect(self.on_minutes_failed)
        b.update_found.connect(self.on_update_found)
        b.update_failed.connect(self.on_update_failed)
        b.update_progress.connect(self.on_update_progress)
        b.update_ready.connect(self.on_update_ready)
        b.repaired.connect(self.on_repaired)
        b.calendar_loaded.connect(self.on_calendar_loaded)
        self.today_meetings: list = []
        self.chosen_cal = None          # Outlook meeting picked for the next recording
        self._cal_loading = False
        self._update_dialog = None
        self._update_cancel = False

        self.timer = QTimer(self, interval=200, timeout=self.tick)
        self.timer.start()
        QTimer.singleShot(800, self._after_start)

    def _analysing(self) -> bool:
        return self.recordings.analyzer is not None

    def _analysis_changed(self, on: bool) -> None:
        for b in (self.start_btn, self.conversation.start_btn, self.btn_minutes):
            b.setEnabled(not on)

    def _tab_changed(self, i: int) -> None:
        page = self.tabs.widget(i)
        if page is not self.recordings:
            self.recordings.stop_playing()
        if page is self.history_tab:
            self.refresh_history()
        elif page is self.recordings:
            self.recordings.refresh()
        elif page is self.settings_tab:
            self.refresh_devices()
        elif page is self.conversation:
            self.conversation.refresh_devices()

    def _after_start(self) -> None:
        res = updater.pop_update_result()
        if res:
            if res.get("ok"):
                notes = updater.changelog_section(res.get("to", ""))
                box = QMessageBox(self)
                box.setWindowTitle(APP_NAME)
                box.setText(f"Updated to version {res.get('to')}. Your meetings and settings were kept.")
                if notes:
                    box.setInformativeText("What's new:")
                    box.setDetailedText(notes)
                box.exec()
            else:
                QMessageBox.warning(self, APP_NAME, "The update could not be installed and the previous version "
                                    f"was restored.\n\n{res.get('error', '')}")
        self.offer_repair()
        self.check_for_updates(user_asked=False)
        self.load_calendar(user_asked=False)
        self.cal_timer = QTimer(self, interval=5 * 60 * 1000, timeout=lambda: self.load_calendar(False))
        self.cal_timer.start()

    # ================================================================== repair
    def offer_repair(self) -> None:
        """Copying a new version over the old one by hand leaves out the libraries it needs."""
        missing = packages.missing()
        if not missing:
            return
        log.warning("missing packages: %s", ", ".join(missing))
        if QMessageBox.question(self, APP_NAME, "Some parts of the app are not installed, so some features will not "
                                f"work:\n\n{', '.join(missing)}\n\nInstall them now? This needs internet and takes "
                                "about a minute.") != QMessageBox.Yes:
            return
        self.start_btn.setEnabled(False)
        self.conversation.start_btn.setEnabled(False)
        self.statusBar().showMessage("Installing missing parts…")
        b = self.bridge

        def run():
            try:
                packages.install()
                b.repaired.emit("")
            except Exception as e:
                log.exception("repair failed")
                b.repaired.emit(str(e))
        threading.Thread(target=run, daemon=True).start()

    def on_repaired(self, error: str) -> None:
        self.start_btn.setEnabled(True)
        self.conversation.start_btn.setEnabled(True)
        if error:
            QMessageBox.warning(self, APP_NAME, f"The missing parts could not be installed:\n\n{error}\n\n"
                                "Close the app and run setup.bat with internet.")
        else:
            QMessageBox.information(self, APP_NAME, "The missing parts are installed. Close the app and open it again.")

    # ================================================================== Live tab
    def _build_live(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        top = QHBoxLayout()
        self.title_edit = QLineEdit(placeholderText="Meeting title (optional)")
        self.cal_btn = QPushButton("📅 Calendar")
        self.cal_btn.setToolTip("Pick today's meeting from your Outlook calendar: fills the title and "
                                "offers the invited people as speaker names.")
        self.cal_btn.clicked.connect(lambda: self.load_calendar(user_asked=True))
        self.cal_label = QLabel("")
        self.cal_label.setStyleSheet("color:#1F4E79;")
        self.source_box = QComboBox()
        for label, key in SOURCES:
            self.source_box.addItem(label, key)
        idx = [k for _, k in SOURCES].index(self.settings.audio_source) if self.settings.audio_source in \
            [k for _, k in SOURCES] else 0
        self.source_box.setCurrentIndex(idx)
        self.start_btn = QPushButton("● Start meeting")
        self.start_btn.setStyleSheet("QPushButton{background:#C62828;color:white;font-weight:bold;padding:8px 16px;}")
        self.start_btn.clicked.connect(self.toggle_meeting)
        self.sub_btn = QPushButton("Subtitles")
        self.sub_btn.setCheckable(True)
        self.sub_btn.toggled.connect(self.toggle_subtitles)
        self.level = QProgressBar(maximum=100, textVisible=False)
        self.level.setFixedWidth(120)
        self.elapsed = QLabel("00:00:00")
        self.elapsed.setFont(QFont("Consolas", 12))
        self.people = QSpinBox(minimum=0, maximum=30, value=self.settings.expected_speakers)
        self.people.setSpecialValueText("Auto")
        self.people.setToolTip("How many people are in the meeting. The app will not create more speakers "
                               "than this. Leave on Auto if you are not sure.")
        self.people.valueChanged.connect(self._people_changed)
        for wd in (self.title_edit, self.cal_btn, self.source_box, QLabel("People"), self.people, self.start_btn,
                   self.sub_btn,
                   QLabel("Level"), self.level, self.elapsed):
            top.addWidget(wd)
        top.setStretch(0, 3)
        top.setStretch(2, 2)
        v.addLayout(top)
        v.addWidget(self.cal_label)
        self.voice_hint = QPushButton("🎤 The app does not know your voice yet. Click here to set it up (20 seconds), "
                                      "so your words and your tasks are marked as yours.")
        self.voice_hint.setStyleSheet("QPushButton{background:#E6F4F1;color:#00695C;border:1px solid #80CBC4;"
                                      "padding:7px;text-align:left;font-weight:bold;}")
        self.voice_hint.clicked.connect(self.set_up_my_voice)
        self.voice_hint.setVisible(self.settings.my_name not in self.store.known_voices())
        v.addWidget(self.voice_hint)
        self.banner = ProblemBanner()
        v.addWidget(self.banner)
        self.teams_status = QLabel("", visible=False)
        self.teams_status.setStyleSheet("color:#1F4E79;font-weight:bold;padding:4px;")
        v.addWidget(self.teams_status)

        split = QSplitter(Qt.Horizontal)
        self.live_view = QTextBrowser()
        self.live_view.setOpenLinks(False)
        split.addWidget(self.live_view)

        side = QWidget()
        sv = QVBoxLayout(side)
        self.speaker_title = QLabel("<b>Speakers: 0</b>")
        sv.addWidget(self.speaker_title)
        self.live_speakers = QListWidget()
        self.live_speakers.itemDoubleClicked.connect(lambda it: self.rename_live_speaker())
        sv.addWidget(self.live_speakers)
        row = QHBoxLayout()
        for text, fn in (("▶ Play", self.play_live_speaker), ("Rename", self.rename_live_speaker),
                         ("Merge…", self.merge_live_speaker), ("Remember voice", self.remember_live_voice),
                         ("This is me", self.mark_live_me)):
            btn = QPushButton(text)
            btn.clicked.connect(fn)
            row.addWidget(btn)
        sv.addLayout(row)
        sv.addWidget(QLabel("<b>My notes</b> (included in the minutes)"))
        self.notes_edit = QPlainTextEdit()
        sv.addWidget(self.notes_edit)
        split.addWidget(side)
        split.setSizes([880, 380])
        v.addWidget(split, 1)
        return w

    def _people_changed(self, n: int) -> None:
        self.settings.expected_speakers = n  # a running meeting picks this up immediately
        self.settings.save()

    # ------------------------------------------------------------------ my voice
    def set_up_my_voice(self) -> None:
        if self.session or self.conversation.session:
            QMessageBox.information(self, APP_NAME, "Stop the live meeting or conversation first.")
            return
        MyVoiceDialog(self.settings, self.store, self).exec()
        self._voice_changed()

    def _voice_changed(self) -> None:
        self.voice_hint.setVisible(self.settings.my_name not in self.store.known_voices())
        self._refresh_voices()

    def _ask_my_name(self) -> bool:
        if not self.settings.my_name:
            name, ok = QInputDialog.getText(self, "My voice", "Your name, as it should appear in the minutes:")
            if ok and name.strip():
                self.settings.my_name = name.strip()
                self.settings.save()
        return bool(self.settings.my_name)

    def mark_live_me(self) -> None:
        key = self._selected_live_key()
        if key is None or not self.session or not self._ask_my_name():
            return
        c = self.session.tracker.clusters.get(key)
        if c is None:
            return
        if c.centroid.size > 1:
            self.store.remember_voice(self.settings.my_name, c.centroid)
        self.session.mark_me(key)
        self._voice_changed()
        self.on_speakers(self.session.speaker_names())
        self.statusBar().showMessage("Your voice is saved. It will be recognised in future meetings.")

    def toggle_meeting(self) -> None:
        if self.session:
            self.stop_meeting()
        else:
            self.start_meeting()

    def start_meeting(self) -> None:
        self.settings.audio_source = self.source_box.currentData()
        self.settings.save()
        typed = self.title_edit.text().strip()
        cal = self.chosen_cal
        if cal is None and self.settings.use_outlook and not typed:
            cal = outlook.current_meeting(self.today_meetings)  # the meeting on now, if any
        title = typed or (cal.subject if cal else "") or time.strftime("Meeting %Y-%m-%d %H:%M")
        self.live_view.clear()
        self.live_speakers.clear()
        self.notes_edit.clear()
        self.speaker_lines.clear()
        self.segment_count = 0
        self.start_btn.setEnabled(False)
        self.start_btn.setText("Loading models…")
        b = self.bridge
        self.session = MeetingSession(self.settings, self.models, self.store, title,
                                      on_segment=b.segment.emit, on_speakers=b.speakers.emit,
                                      on_status=b.status.emit)
        self.session.calendar = cal.to_dict() if cal else None
        if cal:
            self.cal_label.setText(f"📅 Linked to “{cal.subject}” · invited: {', '.join(cal.people) or '—'}")

        def run():
            try:
                b.started.emit(self.session.start())
            except Exception as e:
                log.exception("start failed")
                b.start_failed.emit(str(e))
        threading.Thread(target=run, daemon=True).start()

    def on_started(self, meeting_id: int) -> None:
        self.current_meeting_id = meeting_id
        self.t_start = time.monotonic()
        self.start_btn.setEnabled(True)
        self.start_btn.setText("■ Stop meeting")
        self.source_box.setEnabled(False)

    def on_start_failed(self, msg: str) -> None:
        self.session = None
        self.start_btn.setEnabled(True)
        self.start_btn.setText("● Start meeting")
        QMessageBox.critical(self, APP_NAME, f"Could not start the meeting:\n\n{msg}\n\n"
                             "If models are missing, run setup.bat once with internet.")

    def stop_meeting(self) -> None:
        self.start_btn.setEnabled(False)
        self.start_btn.setText("Finishing…")
        sess = self.session
        notes = self.notes_edit.toPlainText()

        def run():
            self.store.set_notes(sess.meeting_id, notes)
            sess.stop()
            self.bridge.stopped.emit(sess.meeting_id)
        threading.Thread(target=run, daemon=True).start()

    def on_stopped(self, meeting_id: int) -> None:
        self.session = None
        self.chosen_cal = None
        self.title_edit.clear()
        self._update_cal_label()
        self.start_btn.setEnabled(True)
        self.start_btn.setText("● Start meeting")
        self.source_box.setEnabled(True)
        self.level.setValue(0)
        if self.segment_count:
            self.generate_minutes(meeting_id)
        self.show_meeting(meeting_id)
        self.tabs.setCurrentWidget(self.history_tab)

    def tick(self) -> None:
        self.conversation.tick()
        self.recordings.tick()
        self.banner.show_problem(self.session.problem if self.session else "")
        status = self.session.audio_status if self.session else ""
        self.teams_status.setText(status)
        self.teams_status.setVisible(bool(status))
        if self.session and self.session.capture:
            self.level.setValue(min(100, int(self.session.level * 400)))
            s = int(time.monotonic() - self.t_start)
            busy = f"  (processing {self.session.pending})" if self.session.pending > 1 else ""
            self.elapsed.setText(f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}{busy}")

    def on_segment(self, seg: Segment, speaker: str) -> None:
        self.segment_count += 1
        self.speaker_lines[seg.speaker_key] = self.speaker_lines.get(seg.speaker_key, 0) + 1
        sb = self.live_view.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 30
        self.live_view.append(segment_html(seg, speaker, me=bool(speaker) and speaker == self.settings.my_name))
        if at_bottom:
            sb.setValue(sb.maximum())
        if self.overlay and self.overlay.isVisible():
            lang = self.settings.subtitle_language
            text = seg.text if seg.lang == lang else seg.translations.get(lang) or seg.text
            self.overlay.show_text(speaker, text)
        self.on_speakers(self.session.speaker_names() if self.session else {})

    def on_speakers(self, names: dict) -> None:
        sel = self.live_speakers.currentItem()
        sel_key = sel.data(Qt.UserRole) if sel else None
        self.live_speakers.clear()
        for k, n in sorted(names.items()):
            who = f"{n} (me)" if n == self.settings.my_name else n
            it = QListWidgetItem(f"{who}   ({self.speaker_lines.get(k, 0)} lines)")
            it.setData(Qt.UserRole, k)
            it.setForeground(Qt.GlobalColor.black)
            it.setIcon(_dot(speaker_color(k)))
            self.live_speakers.addItem(it)
            if k == sel_key:
                self.live_speakers.setCurrentItem(it)
        self.speaker_title.setText(f"<b>Speakers: {len(names)}</b>")

    def _selected_live_key(self) -> int | None:
        it = self.live_speakers.currentItem()
        return it.data(Qt.UserRole) if it else None

    def _ask_name(self, current: str, invited: list[str]) -> tuple[str, bool]:
        """Name picker: invited people and remembered voices first, or type any name."""
        choices = [current] + [n for n in invited if n != current]
        choices += [n for n in sorted(self.store.known_voices()) if n not in choices]
        label = "Pick an invited person or type a name:" if invited else "Name:"
        return QInputDialog.getItem(self, "Rename speaker", label, choices, 0, True)

    # ------------------------------------------------------------------ Outlook calendar
    def load_calendar(self, user_asked: bool) -> None:
        if not self.settings.use_outlook:
            if user_asked:
                QMessageBox.information(self, APP_NAME, "Turn on “Use my Outlook calendar” in Settings first.")
            return
        if self._cal_loading or (self.session and not user_asked):
            return
        self._cal_loading = True
        if user_asked:
            self.statusBar().showMessage("Reading today's meetings from Outlook…")
        b = self.bridge

        def run():
            try:
                meetings = outlook.meetings_for()
            except Exception:
                log.exception("calendar read failed")
                meetings = []
            b.calendar_loaded.emit(meetings, user_asked)
        threading.Thread(target=run, daemon=True).start()

    def on_calendar_loaded(self, meetings: list, user_asked: bool) -> None:
        self._cal_loading = False
        self.today_meetings = meetings
        if user_asked:
            if not meetings:
                QMessageBox.information(self, APP_NAME, "No meetings found today in Outlook.\n\nThis works with the "
                                        "classic Outlook desktop app (not the “new Outlook”). Outlook must be "
                                        "set up on this PC.")
            else:
                none = "— No calendar meeting —"
                now = outlook.current_meeting(meetings)
                labels = [m.label() for m in meetings]
                idx = meetings.index(now) if now in meetings else 0
                choice, ok = QInputDialog.getItem(self, "Today's meetings", "Which meeting are you recording?",
                                                  labels + [none], idx, False)
                if ok:
                    self.chosen_cal = None if choice == none else meetings[labels.index(choice)]
                    if self.chosen_cal:
                        self.title_edit.setText(self.chosen_cal.subject)
            self.statusBar().showMessage(f"{len(meetings)} meetings in today's calendar")
        self._update_cal_label()

    def _update_cal_label(self) -> None:
        if self.session:
            return
        cal = self.chosen_cal
        if cal:
            self.cal_label.setText(f"📅 Next recording: “{cal.subject}” {cal.start:%H:%M}–{cal.end:%H:%M} · "
                                   f"invited: {', '.join(cal.people) or '—'}")
            return
        now = outlook.current_meeting(self.today_meetings) if self.settings.use_outlook else None
        self.cal_label.setText(f"📅 In your calendar now: “{now.subject}” ({len(now.people)} invited) – "
                               "used automatically if you leave the title empty" if now else "")

    def play_live_speaker(self) -> None:
        key = self._selected_live_key()
        clip = self.session.speaker_clip(key) if (self.session and key is not None) else None
        self._play(clip)

    def _play(self, clip) -> None:
        if clip is None or len(clip) == 0:
            QMessageBox.information(self, APP_NAME, "No voice sample yet for this speaker "
                                    "(they need one sentence of at least 1.5 seconds).")
            return
        self.statusBar().showMessage(f"Playing {len(clip) / 16000:.0f} s of this speaker's voice…")
        play_clip(clip, on_error=self.bridge.status.emit)

    def rename_live_speaker(self) -> None:
        key = self._selected_live_key()
        if key is None or not self.session:
            return
        cur = self.session.speaker_names().get(key, "")
        invited = outlook_people(self.session.calendar) if self.session.calendar else []
        name, ok = self._ask_name(cur, invited or [])
        if ok and name.strip():
            self.session.rename_speaker(key, name.strip())
            self.on_speakers(self.session.speaker_names())

    def merge_live_speaker(self) -> None:
        key = self._selected_live_key()
        if key is None or not self.session:
            return
        names = self.session.speaker_names()
        others = [f"{n} [{k}]" for k, n in names.items() if k != key]
        if not others:
            return
        choice, ok = QInputDialog.getItem(self, "Merge speakers",
                                          f"“{names[key]}” is the same person as:", others, 0, False)
        if ok:
            into = int(choice.rsplit("[", 1)[1].rstrip("]"))
            self.speaker_lines[into] = self.speaker_lines.get(into, 0) + self.speaker_lines.pop(key, 0)
            self.session.merge_speakers(key, into)
            self.on_speakers(self.session.speaker_names())

    def remember_live_voice(self) -> None:
        key = self._selected_live_key()
        if key is None or not self.session:
            return
        c = self.session.tracker.clusters.get(key)
        self._remember(c.name if c else "", c.centroid if c else None)

    def _remember(self, name: str, emb) -> None:
        if emb is None:
            QMessageBox.information(self, APP_NAME, "Not enough speech from this speaker yet.")
            return
        if name.startswith("Speaker "):
            name, ok = QInputDialog.getText(self, "Remember voice", "Name for this voice:")
            if not ok or not name.strip():
                return
        self.store.remember_voice(name.strip(), emb)
        self.statusBar().showMessage(f"Voice saved: {name}. It will be recognised in future meetings.")

    def toggle_subtitles(self, on: bool) -> None:
        if on:
            if not self.overlay:
                self.overlay = SubtitleOverlay(self.settings.subtitle_font_size, self.settings.subtitle_opacity)
            self.overlay.show()
        elif self.overlay:
            self.overlay.hide()

    # ================================================================== History tab
    def _build_history(self) -> QWidget:
        w = QWidget()
        split = QSplitter(Qt.Horizontal, w)
        lay = QVBoxLayout(w)
        lay.addWidget(split)
        left = QWidget()
        lv = QVBoxLayout(left)
        self.search_edit = QLineEdit(placeholderText="Search all meetings (Arabic, English, Urdu)…")
        self.search_edit.returnPressed.connect(self.run_search)
        self.search_edit.textChanged.connect(lambda t: not t and self.refresh_history())
        lv.addWidget(self.search_edit)
        self.meeting_list = QListWidget()
        self.meeting_list.currentItemChanged.connect(self._history_selected)
        lv.addWidget(self.meeting_list)
        split.addWidget(left)

        right = QWidget()
        rv = QVBoxLayout(right)
        bar = QHBoxLayout()
        self.btn_minutes = QPushButton("Generate minutes")
        self.btn_minutes.clicked.connect(lambda: self.generate_minutes(self.current_meeting_id))
        bar.addWidget(self.btn_minutes)
        for text, fmt in (("Export Word", "docx"), ("Export PDF", "pdf"), ("Export Excel", "xlsx")):
            btn = QPushButton(text)
            btn.clicked.connect(lambda _=False, f=fmt: self.export(f))
            bar.addWidget(btn)
        for text, fn in (("Speakers…", self.edit_history_speakers), ("Rename", self.rename_meeting),
                         ("Delete", self.delete_meeting)):
            btn = QPushButton(text)
            btn.clicked.connect(fn)
            bar.addWidget(btn)
        bar.addStretch(1)
        rv.addLayout(bar)
        self.meeting_view = QTextBrowser()
        self.meeting_view.setOpenLinks(False)
        rv.addWidget(self.meeting_view)
        split.addWidget(right)
        split.setSizes([330, 950])
        return w

    def refresh_history(self) -> None:
        self.meeting_list.blockSignals(True)
        self.meeting_list.clear()
        for m in self.store.list_meetings():
            mark = "✓" if m["has_minutes"] else "…"
            it = QListWidgetItem(f"{m['title']}\n{m['started_at'].replace('T', ' ')[:16]}  ·  "
                                 f"{m['speakers']} speakers  ·  minutes {mark}")
            it.setData(Qt.UserRole, (m["id"], None))
            self.meeting_list.addItem(it)
            if m["id"] == self.current_meeting_id:
                self.meeting_list.setCurrentItem(it)
        self.meeting_list.blockSignals(False)

    def run_search(self) -> None:
        q = self.search_edit.text().strip()
        if not q:
            return self.refresh_history()
        self.meeting_list.clear()
        hits = self.store.search(q)
        for h in hits:
            it = QListWidgetItem(f"{h['title']}  ({h['started_at'][:10]})\n   {h['snippet']}")
            it.setData(Qt.UserRole, (h["meeting_id"], h["segment_id"]))
            self.meeting_list.addItem(it)
        self.statusBar().showMessage(f"{len(hits)} results for “{q}”")

    def _history_selected(self, it: QListWidgetItem | None, _prev=None) -> None:
        if it:
            mid, seg = it.data(Qt.UserRole)
            self.show_meeting(mid, seg)

    def show_meeting(self, meeting_id: int, segment_id: int | None = None) -> None:
        m = self.store.get_meeting(meeting_id)
        if not m:
            return
        self.current_meeting_id = meeting_id
        self.meeting_view.setHtml(minutes_html(m) + "<hr/>" + transcript_html(m, segment_id))
        if segment_id:
            self.meeting_view.scrollToAnchor(f"seg{segment_id}")
        self.btn_minutes.setText("Regenerate minutes" if m.minutes else "Generate minutes")

    def generate_minutes(self, meeting_id: int | None) -> None:
        if meeting_id is None:
            return
        if self.session or self.conversation.session or self._analysing():
            QMessageBox.information(self, APP_NAME, "Stop the live meeting, conversation or analysis first.")
            return
        self.models.release()  # free GPU memory for the language model
        self.btn_minutes.setEnabled(False)
        writer = MinutesWriter(self.settings)
        m = self.store.get_meeting(meeting_id)
        b = self.bridge

        def run():
            try:
                b.minutes_done.emit(meeting_id, writer.write(m, progress=b.status.emit))
            except OllamaError as e:
                b.minutes_failed.emit(meeting_id, str(e))
            except Exception as e:
                log.exception("minutes failed")
                b.minutes_failed.emit(meeting_id, str(e))
        threading.Thread(target=run, daemon=True).start()

    def on_minutes_done(self, meeting_id: int, minutes: dict) -> None:
        self.store.set_minutes(meeting_id, minutes)
        m = self.store.get_meeting(meeting_id)
        if minutes.get("title") and m.title.startswith("Meeting 20"):
            self.store.rename_meeting(meeting_id, minutes["title"])
            self.store.save()
        self.btn_minutes.setEnabled(True)
        n = sum(bool(a.get("mine")) for a in minutes.get("action_items") or [])
        self.statusBar().showMessage(f"Minutes ready. You have {n} task{'' if n == 1 else 's'} from this meeting."
                                     if minutes.get("me") else "Minutes ready")
        if self.current_meeting_id == meeting_id:
            self.show_meeting(meeting_id)
        self.refresh_history()

    def on_minutes_failed(self, meeting_id: int, msg: str) -> None:
        self.btn_minutes.setEnabled(True)
        self.statusBar().showMessage("Minutes failed")
        QMessageBox.warning(self, APP_NAME, f"Could not write the minutes:\n\n{msg}")

    def export(self, fmt: str) -> None:
        if self.current_meeting_id is not None:
            self.export_meeting(self.current_meeting_id, fmt)

    def export_meeting(self, meeting_id: int, fmt: str) -> None:
        m = self.store.get_meeting(meeting_id)
        default = Path.home() / "Documents" / f"{safe_filename((m.minutes or {}).get('title') or m.title)}.{fmt}"
        filters = {"docx": "Word (*.docx)", "pdf": "PDF (*.pdf)", "xlsx": "Excel (*.xlsx)"}
        path, _ = QFileDialog.getSaveFileName(self, "Export", str(default), filters[fmt])
        if not path:
            return
        try:
            {"docx": export_docx, "pdf": export_pdf, "xlsx": export_xlsx}[fmt](m, Path(path))
        except Exception as e:
            log.exception("export failed")
            QMessageBox.critical(self, APP_NAME, f"Export failed: {e}")
            return
        self.statusBar().showMessage(f"Saved {path}")

    def rename_meeting(self) -> None:
        if self.current_meeting_id is None:
            return
        m = self.store.get_meeting(self.current_meeting_id)
        title, ok = QInputDialog.getText(self, "Rename meeting", "Title:", text=m.title)
        if ok and title.strip():
            self.store.rename_meeting(m.id, title.strip())
            self.store.save()
            self.refresh_history()
            self.show_meeting(m.id)

    def delete_meeting(self) -> None:
        if self.current_meeting_id is None:
            return
        m = self.store.get_meeting(self.current_meeting_id)
        if QMessageBox.question(self, APP_NAME, f"Delete “{m.title}” permanently, with its audio recording?") == QMessageBox.Yes:
            self.store.delete_meeting(m.id)
            self.current_meeting_id = None
            self.meeting_view.clear()
            self.refresh_history()

    def edit_history_speakers(self) -> None:
        if self.current_meeting_id is not None:
            self.edit_speakers(self.current_meeting_id)
            self.show_meeting(self.current_meeting_id)

    def edit_speakers(self, meeting_id: int) -> None:
        m = self.store.get_meeting(meeting_id)
        if not m.speakers:
            return
        lines = {}
        for sg in m.segments:
            lines[sg.speaker_key] = lines.get(sg.speaker_key, 0) + 1
        regroup_item = "↻ Re-group all speakers of this meeting…"
        items = [f"{n}  ({lines.get(k, 0)} lines) [{k}]" for k, n in sorted(m.speakers.items())] + [regroup_item]
        choice, ok = QInputDialog.getItem(self, "Speakers", "Choose a speaker:", items, 0, False)
        if not ok:
            return
        if choice == regroup_item:
            return self.regroup_history_speakers(m.id)
        items = items[:-1]
        key = int(choice.rsplit("[", 1)[1].rstrip("]"))
        while True:
            action, ok = QInputDialog.getItem(self, "Speakers", f"{m.speakers[key]}:",
                                              ["▶ Play voice", "Rename", "This is me", "Merge into another speaker",
                                               "Remember this voice"], 0, False)
            if not ok:
                return
            if not action.startswith("▶"):
                break
            self._play(self.store.speaker_clip(m.id, key))
        if action == "Rename":
            name, ok = self._ask_name(m.speakers[key], m.invitees)
            if ok and name.strip():
                self.store.rename_speaker(m.id, key, name.strip())
        elif action == "This is me":
            if self._ask_my_name():
                emb = self.store.speaker_embedding(m.id, key)
                if emb is not None:
                    self.store.remember_voice(self.settings.my_name, emb)
                self.store.mark_me(m.id, key, self.settings.my_name)
                self._voice_changed()
        elif action.startswith("Merge"):
            others = [i for i in items if not i.endswith(f"[{key}]")]
            if not others:
                return
            target, ok = QInputDialog.getItem(self, "Merge", "Same person as:", others, 0, False)
            if ok:
                self.store.merge_speakers(m.id, key, int(target.rsplit("[", 1)[1].rstrip("]")))
        else:
            self._remember(m.speakers[key], self.store.speaker_embedding(m.id, key))
        self.store.save()

    def regroup_history_speakers(self, meeting_id: int) -> None:
        n, ok = QInputDialog.getInt(self, "Re-group speakers",
                                    "How many people were in this meeting?\n(0 = detect automatically)",
                                    self.settings.expected_speakers, 0, 30)
        if not ok:
            return
        count = self.store.regroup_speakers(meeting_id, n, self.settings.regroup_threshold)
        self.refresh_history()
        self.statusBar().showMessage(f"Grouped into {count} speakers. Names you gave were kept.")

    # ================================================================== Settings tab
    def _build_settings(self) -> QWidget:
        s = self.settings
        w = QWidget()
        outer = QHBoxLayout(w)
        col1, col2 = QVBoxLayout(), QVBoxLayout()
        outer.addLayout(col1, 1)
        outer.addLayout(col2, 1)

        g = QGroupBox("Speech recognition")
        f = QFormLayout(g)
        self.s_whisper = QComboBox(editable=True)
        self.s_whisper.addItems(["large-v3", "large-v3-turbo", "medium"])
        self.s_whisper.setCurrentText(s.whisper_model)
        f.addRow("Whisper model", self.s_whisper)
        self.s_device = QComboBox()
        self.s_device.addItems(["auto", "cuda", "cpu"])
        self.s_device.setCurrentText(s.device)
        f.addRow("Processor", self.s_device)
        self.s_spoken = {code: QCheckBox(LANGUAGES[code]["name"]) for code in LANGUAGES}
        row = QHBoxLayout()
        for code, cb in self.s_spoken.items():
            cb.setChecked(code in s.spoken_languages)
            row.addWidget(cb)
        f.addRow("Languages spoken", row)
        col1.addWidget(g)

        g = QGroupBox("Translation and subtitles")
        f = QFormLayout(g)
        self.s_targets = {code: QCheckBox(LANGUAGES[code]["name"]) for code in LANGUAGES}
        row = QHBoxLayout()
        for code, cb in self.s_targets.items():
            cb.setChecked(code in s.translate_to)
            row.addWidget(cb)
        f.addRow("Translate into", row)
        self.s_sub_lang = QComboBox()
        for code, info in LANGUAGES.items():
            self.s_sub_lang.addItem(info["name"], code)
        self.s_sub_lang.setCurrentIndex(list(LANGUAGES).index(s.subtitle_language))
        f.addRow("Subtitle language", self.s_sub_lang)
        self.s_sub_size = QSpinBox(minimum=12, maximum=60, value=s.subtitle_font_size)
        f.addRow("Subtitle size", self.s_sub_size)
        col1.addWidget(g)

        g = QGroupBox("Audio devices")
        f = QFormLayout(g)
        self.s_mic = QComboBox()
        f.addRow("Microphone", self.s_mic)
        self.s_spk = QComboBox()
        f.addRow("Speakers / headset (for Teams, Zoom)", self.s_spk)
        refresh = QPushButton("↻ Refresh devices")
        refresh.setToolTip("Connected a Bluetooth headset? Click to list it.")
        refresh.clicked.connect(self.refresh_devices)
        f.addRow("", refresh)
        self.refresh_devices()
        self.s_audio = QCheckBox("Save the audio of meetings (encrypted, about 60 MB an hour)")
        self.s_audio.setChecked(s.save_audio)
        f.addRow("", self.s_audio)
        self.s_vad = QDoubleSpinBox(minimum=0.1, maximum=0.9, singleStep=0.05, value=s.vad_threshold)
        f.addRow("Speech sensitivity (lower = more sensitive)", self.s_vad)
        col1.addWidget(g)
        col1.addStretch(1)

        g = QGroupBox("Speakers")
        f = QFormLayout(g)
        self.s_spk_thr = QDoubleSpinBox(minimum=0.15, maximum=0.9, singleStep=0.05, value=s.speaker_threshold)
        self.s_spk_thr.setToolTip("Lower = fewer speakers (one person is less often split in two). "
                                  "Higher = more speakers. Default 0.35.")
        f.addRow("Speaker separation (lower = fewer speakers)", self.s_spk_thr)
        self.s_voice_thr = QDoubleSpinBox(minimum=0.4, maximum=0.95, singleStep=0.05, value=s.voice_match_threshold)
        f.addRow("Known-voice match", self.s_voice_thr)
        my = QPushButton("🎤 My name and voice…")
        my.clicked.connect(self.set_up_my_voice)
        f.addRow("My voice", my)
        self.voices_list = QListWidget()
        f.addRow("Remembered voices", self.voices_list)
        btn = QPushButton("Forget selected voice")
        btn.clicked.connect(self.forget_voice)
        f.addRow("", btn)
        self._refresh_voices()
        col2.addWidget(g)

        g = QGroupBox("Meeting minutes (local AI via Ollama)")
        f = QFormLayout(g)
        self.s_llm = QComboBox(editable=True)
        self.s_llm.addItems(["qwen3:8b", "qwen3:14b", "gemma3:12b", "qwen2.5:7b"])
        self.s_llm.setCurrentText(s.llm_model)
        f.addRow("Model", self.s_llm)
        self.s_min_lang = QComboBox()
        for code, info in LANGUAGES.items():
            self.s_min_lang.addItem(info["name"], code)
        self.s_min_lang.setCurrentIndex(list(LANGUAGES).index(s.minutes_language))
        f.addRow("Minutes language", self.s_min_lang)
        self.s_ollama = QLineEdit(s.ollama_url)
        f.addRow("Ollama address", self.s_ollama)
        col2.addWidget(g)

        g = QGroupBox("Technical vocabulary (one per line)")
        gv = QVBoxLayout(g)
        uv = user_vocabulary()
        gv.addWidget(QLabel("Extra terms (company names, systems, people):"))
        self.s_terms = QPlainTextEdit("\n".join(uv.get("terms", [])))
        self.s_terms.setMaximumHeight(90)
        gv.addWidget(self.s_terms)
        gv.addWidget(QLabel("Corrections  heard = correct   e.g.  فورتي جيت = FortiGate"))
        self.s_corr = QPlainTextEdit("\n".join(f"{k} = {v}" for k, v in uv.get("corrections", {}).items()))
        self.s_corr.setMaximumHeight(90)
        gv.addWidget(self.s_corr)
        col2.addWidget(g)

        g = QGroupBox(f"Calendar and updates (this is version {__version__})")
        f = QFormLayout(g)
        self.s_repo = QLineEdit(s.update_repo, placeholderText="owner/name, e.g. honeysep89/meeting-assistant")
        f.addRow("GitHub repository", self.s_repo)
        self.s_outlook = QCheckBox("Use my Outlook calendar (classic Outlook) for titles and invitees")
        self.s_outlook.setChecked(s.use_outlook)
        f.addRow("", self.s_outlook)
        self.s_autocheck = QCheckBox("Check for updates when the app opens (if online)")
        self.s_autocheck.setChecked(s.check_updates)
        f.addRow("", self.s_autocheck)
        btn = QPushButton("Check for updates now")
        btn.clicked.connect(lambda: (self.save_settings(), self.check_for_updates(user_asked=True)))
        f.addRow("", btn)
        col1.insertWidget(col1.count() - 1, g)  # above the stretch

        save = QPushButton("Save settings")
        save.clicked.connect(self.save_settings)
        col2.addWidget(save)
        info = QLabel(f"Data folder: {app_home()}\nAll meetings are stored encrypted on this PC only.")
        info.setStyleSheet("color:#666;")
        info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        col2.addWidget(info)
        col2.addStretch(1)
        return w

    def save_settings(self) -> None:
        s = self.settings
        s.whisper_model = self.s_whisper.currentText().strip()
        s.device = self.s_device.currentText()
        s.spoken_languages = [c for c, cb in self.s_spoken.items() if cb.isChecked()] or ["ar", "en"]
        s.translate_to = [c for c, cb in self.s_targets.items() if cb.isChecked()]
        s.subtitle_language = self.s_sub_lang.currentData()
        s.subtitle_font_size = self.s_sub_size.value()
        s.mic_device = self.s_mic.currentData()
        s.speaker_device = self.s_spk.currentData()
        s.save_audio = self.s_audio.isChecked()
        s.vad_threshold = self.s_vad.value()
        s.speaker_threshold = self.s_spk_thr.value()
        s.voice_match_threshold = self.s_voice_thr.value()
        s.llm_model = self.s_llm.currentText().strip()
        s.minutes_language = self.s_min_lang.currentData()
        s.ollama_url = self.s_ollama.text().strip().rstrip("/")
        s.update_repo = self.s_repo.text().strip().strip("/") or Settings.update_repo
        s.check_updates = self.s_autocheck.isChecked()
        s.use_outlook = self.s_outlook.isChecked()
        s.save()
        terms = [t.strip() for t in self.s_terms.toPlainText().splitlines() if t.strip()]
        corr = {}
        for line in self.s_corr.toPlainText().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                if k.strip() and v.strip():
                    corr[k.strip()] = v.strip()
        save_user_vocabulary(terms, corr)
        if not (self.session or self.conversation.session or self._analysing()):
            self.models.release()  # reload with new settings next meeting
        if self.overlay:
            self.overlay.deleteLater()
            self.overlay = None
            self.sub_btn.setChecked(False)
        self.statusBar().showMessage("Settings saved")

    def refresh_devices(self) -> None:
        devs = list_devices()
        for box, names, saved in ((self.s_mic, devs["mics"], self.settings.mic_device),
                                  (self.s_spk, devs["speakers"], self.settings.speaker_device)):
            current = box.currentData() if box.count() else saved
            box.blockSignals(True)
            box.clear()
            box.addItem("Windows default", "")
            for n in names:
                box.addItem(n, n)
            if current and box.findData(current) < 0:
                box.addItem(f"{current} (not connected)", current)
            box.setCurrentIndex(max(0, box.findData(current)))
            box.blockSignals(False)
        self.statusBar().showMessage(f"Found {len(devs['mics'])} microphones and {len(devs['speakers'])} outputs")

    # ================================================================== updates
    def check_for_updates(self, user_asked: bool) -> None:
        s = self.settings
        if not s.update_repo:
            if user_asked:
                QMessageBox.information(self, APP_NAME, "Enter the GitHub repository for updates first "
                                        "(Settings → Updates), e.g. yourname/meeting-assistant.")
            return
        if not user_asked:
            if not s.check_updates:     # one small request each time the app opens
                return
        b = self.bridge

        def run():
            try:
                b.update_found.emit(updater.check(s.update_repo), user_asked)
            except Exception as e:
                log.info("update check failed: %s", e)
                b.update_failed.emit(str(e), user_asked)
        threading.Thread(target=run, daemon=True).start()

    def on_update_found(self, info, user_asked: bool) -> None:
        if info is None:
            if user_asked:
                QMessageBox.information(self, APP_NAME, f"You have the latest version ({__version__}).")
            return
        if not user_asked and info.version == self.settings.skipped_version:
            return
        box = QMessageBox(self)
        box.setWindowTitle(APP_NAME)
        box.setText(f"Version {info.version} is available (you have {__version__}).")
        box.setInformativeText("Install it now? The app restarts. Your meetings, settings and models are kept.")
        box.setDetailedText(info.notes or "No release notes.")
        install = box.addButton("Install now", QMessageBox.AcceptRole)
        box.addButton("Later", QMessageBox.RejectRole)
        skip = box.addButton("Skip this version", QMessageBox.DestructiveRole)
        box.exec()
        if box.clickedButton() is skip:
            self.settings.skipped_version = info.version
            self.settings.save()
        elif box.clickedButton() is install:
            self.install_update(info)

    def on_update_failed(self, msg: str, user_asked: bool) -> None:
        if self._update_dialog:
            self._update_dialog.close()
            self._update_dialog = None
        if user_asked:
            QMessageBox.warning(self, APP_NAME, f"Update problem:\n\n{msg}")

    def install_update(self, info) -> None:
        ok, why = updater.can_self_update()
        if not ok:
            QMessageBox.information(self, APP_NAME, f"{why}\n\nDownload it yourself from:\n{info.page_url}")
            return
        if self.session or self.conversation.session or self._analysing():
            QMessageBox.information(self, APP_NAME, "Stop the live meeting, conversation or analysis first, then install the update.")
            return
        from PySide6.QtWidgets import QProgressDialog
        self._update_cancel = False
        dlg = QProgressDialog(f"Downloading version {info.version}…", "Cancel", 0, 100, self)
        dlg.setWindowTitle(APP_NAME)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.canceled.connect(lambda: setattr(self, "_update_cancel", True))
        dlg.show()
        self._update_dialog = dlg
        b = self.bridge

        def run():
            try:
                z = updater.download(info, progress=b.update_progress.emit, cancelled=lambda: self._update_cancel)
                b.update_ready.emit(updater.stage(z, info.version), info.version)
            except Exception as e:
                log.exception("update download failed")
                b.update_failed.emit(str(e), True)
        threading.Thread(target=run, daemon=True).start()

    def on_update_progress(self, done: int, total: int) -> None:
        if self._update_dialog and total:
            self._update_dialog.setValue(int(done * 100 / total))
            self._update_dialog.setLabelText(f"Downloading… {done / 1e6:.1f} of {total / 1e6:.1f} MB")

    def on_update_ready(self, staged, version: str) -> None:
        if self._update_dialog:
            self._update_dialog.close()
            self._update_dialog = None
        QMessageBox.information(self, APP_NAME, f"Version {version} is ready. The app will now close, install "
                                "the update and open again (this can take a minute).")
        self.store.save()
        updater.launch_installer(staged, version)
        QApplication.instance().quit()

    def _refresh_voices(self) -> None:
        self.voices_list.clear()
        for name in sorted(self.store.known_voices()):
            it = QListWidgetItem(f"{name} (me)" if name == self.settings.my_name else name)
            it.setData(Qt.UserRole, name)
            self.voices_list.addItem(it)

    def forget_voice(self) -> None:
        it = self.voices_list.currentItem()
        if it:
            self.store.forget_voice(it.data(Qt.UserRole))
            self._voice_changed()

    # ================================================================== shutdown
    def closeEvent(self, e) -> None:
        if self.session:
            if QMessageBox.question(self, APP_NAME, "A meeting is running. Stop and save it?") != QMessageBox.Yes:
                e.ignore()
                return
            self.store.set_notes(self.session.meeting_id, self.notes_edit.toPlainText())
            self.session.stop()
        if self.conversation.session:
            self.conversation.session.stop()
        self.recordings.stop_playing()
        self.recordings.cancel()
        if self.overlay:
            self.overlay.close()
        self.store.save()
        e.accept()


def outlook_people(calendar: dict) -> list[str]:
    names, seen = [], set()
    for n in [calendar.get("organizer", "")] + [a["name"] for a in calendar.get("attendees", [])
                                                if not a.get("declined")]:
        if n and n.lower() not in seen:
            seen.add(n.lower())
            names.append(n)
    return names


def _dot(color: str) -> QIcon:
    from PySide6.QtGui import QColor, QPainter, QPixmap
    pm = QPixmap(12, 12)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor(color))
    p.setPen(Qt.NoPen)
    p.drawEllipse(1, 1, 10, 10)
    p.end()
    return QIcon(pm)


def _setup_logging() -> None:
    logdir = app_home() / "logs"
    logdir.mkdir(exist_ok=True)
    h = RotatingFileHandler(logdir / "app.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    logging.basicConfig(level=logging.INFO, handlers=[h, logging.StreamHandler()],
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main() -> None:
    import os
    if sys.stdout is None:  # started with pythonw.exe: give libraries somewhere to print
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = sys.stdout
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never reach the internet at runtime
    _setup_logging()
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setFont(QFont("Segoe UI", 10))
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
