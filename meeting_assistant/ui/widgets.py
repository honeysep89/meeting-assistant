"""Shared UI helpers: HTML rendering of transcript lines and minutes, subtitle overlay."""
from __future__ import annotations

from html import escape

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QFont, QMouseEvent
from PySide6.QtWidgets import QLabel, QSizeGrip, QVBoxLayout, QWidget, QHBoxLayout

from ..config import LANGUAGES
from ..export import is_rtl
from ..minutes import fmt_time, tasks_by_person
from ..storage import Meeting, Segment

SPEAKER_COLORS = ["#1F77B4", "#D62728", "#2CA02C", "#9467BD", "#FF7F0E", "#17BECF",
                  "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22"]


def speaker_color(key: int | None) -> str:
    return SPEAKER_COLORS[((key or 1) - 1) % len(SPEAKER_COLORS)]


def _p(text: str, style: str = "") -> str:
    d = "rtl" if is_rtl(text) else "ltr"
    align = "right" if d == "rtl" else "left"
    return f'<p dir="{d}" align="{align}" style="margin:2px 0;{style}">{escape(text)}</p>'


ME_COLOR = "#00695C"


def segment_html(seg: Segment, speaker: str, highlight: str = "", me: bool = False) -> str:
    color = ME_COLOR if me else speaker_color(seg.speaker_key)
    speaker += " (me)" if me else ""
    lang = LANGUAGES.get(seg.lang, {"name": seg.lang})["name"]
    head = (f'<p dir="ltr" align="left" style="margin:10px 0 0 0;"><span style="color:{color};font-weight:bold;">{escape(speaker)}</span>'
            f' <span style="color:#888;font-size:small;">{fmt_time(seg.start)} · {lang}</span></p>')
    body = _p(seg.text, "font-size:15px;")
    trs = "".join(
        _p(f"{tr}", "color:#555;font-size:13px;")
        for _l, tr in seg.translations.items() if tr)
    bg = ' bgcolor="#FFF6C8"' if highlight else ' bgcolor="#E6F4F1"' if me else ""
    # a table cell isolates each line's text direction from the previous one
    return f'<table width="100%" cellspacing="0" cellpadding="0"><tr><td{bg}>{head}{body}{trs}</td></tr></table>'


def _task_table(tasks: list[dict], columns: list[tuple[str, str, int]]) -> str:
    def cell(text: str) -> str:
        d = "rtl" if is_rtl(text) else "ltr"
        return f'<td dir="{d}" align="{"right" if d == "rtl" else "left"}">{escape(text)}</td>'
    head = "".join(f'<th align="left" width="{w}%">{label}</th>' for label, _, w in columns)
    rows = "".join("<tr>" + "".join(cell(a.get(key, "") or "—") for _, key, _ in columns) + "</tr>" for a in tasks)
    return (f'<table border="1" cellspacing="0" cellpadding="5" width="100%"><tr bgcolor="#DDEBF7">{head}</tr>{rows}</table>')


def tasks_html(mins: dict) -> str:
    """My tasks first, then everybody's tasks, person by person."""
    out, me = [], mins.get("me", "")
    if me:
        mine = [a for a in mins.get("action_items") or [] if a.get("mine")]
        out.append(f'<h3 style="color:{ME_COLOR};">My tasks ({len(mine)})</h3>')
        out.append(_task_table(mine, [("What I have to do", "task", 60), ("Asked by", "assigned_by", 18),
                                      ("Deadline", "deadline", 22)]) if mine
                   else "<p>Nobody gave you a task in this meeting.</p>")
    people = tasks_by_person(mins)
    if people:
        out.append("<h3>Tasks by person</h3>")
        for name, tasks in people:
            who = f"{name} (me)" if me and name == me else name
            out.append(f'<p style="margin:10px 0 3px 0;"><b>{escape(who)}</b> · {len(tasks)}</p>')
            out.append(_task_table(tasks, [("Task", "task", 60), ("Asked by", "assigned_by", 18),
                                           ("Deadline", "deadline", 22)]))
    return "".join(out)


def minutes_html(m: Meeting, missing: str = "No minutes yet. Click “Generate minutes”.") -> str:
    out = [f"<h2>{escape((m.minutes or {}).get('title') or m.title)}</h2>",
           f'<p style="color:#666;">{escape(m.started_at.replace("T", " "))}'
           f' · {len(set(s.speaker_key for s in m.segments))} speakers · {len(m.segments)} lines</p>']
    mins = m.minutes
    if not mins:
        out.append('<p style="color:#a60;"><i>' + escape(missing) + '</i></p>')
    else:
        out.append(tasks_html(mins))
        out.append("<h3>Summary</h3>" + _p(mins.get("summary", "")))
        for label, key in (("Key points", "key_points"), ("Decisions", "decisions"),
                           ("Open questions and risks", "open_questions")):
            items = mins.get(key) or []
            if items:
                out.append(f"<h3>{label}</h3>" + "".join(_p("• " + i) for i in items))
        if mins.get("next_meeting"):
            out.append("<h3>Next meeting</h3>" + _p(mins["next_meeting"]))
    if m.notes.strip():
        out.append("<h3>My notes</h3>" + "".join(_p(l) for l in m.notes.splitlines() if l.strip()))
    return "".join(out)


def transcript_html(m: Meeting, highlight_segment: int | None = None) -> str:
    parts = ["<h3>Transcript</h3>"]
    for s in m.segments:
        name = m.speakers.get(s.speaker_key, f"Speaker {s.speaker_key}")
        anchor = f'<a name="seg{s.id}"></a>'
        parts.append(anchor + segment_html(s, name, "x" if s.id == highlight_segment else "", m.is_me(s.speaker_key)))
    return "".join(parts)


class ProblemBanner(QLabel):
    """A warning that stays on screen for as long as the problem lasts."""

    def __init__(self):
        super().__init__(wordWrap=True, visible=False)
        self.setTextFormat(Qt.PlainText)
        self.setStyleSheet("background:#FFF3E0;color:#B23C00;border:1px solid #E65100;padding:8px;"
                           "font-size:15px;font-weight:bold;")

    def show_problem(self, text: str) -> None:
        if text != self.text():
            self.setText(text)
            self.setVisible(bool(text))


class SubtitleOverlay(QWidget):
    """Always-on-top, semi-transparent caption bar. Drag to move, corner to resize."""

    def __init__(self, font_size: int = 26, opacity: float = 0.8):
        super().__init__(None, Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setWindowTitle("Live subtitles")
        self._drag: QPoint | None = None
        self.box = QWidget(self)
        self.box.setObjectName("box")
        self.box.setStyleSheet(f"#box {{ background: rgba(0,0,0,{int(opacity * 255)}); border-radius: 10px; }}")
        self.label = QLabel("Subtitles will appear here…", self.box)
        self.label.setWordWrap(True)
        self.label.setAlignment(Qt.AlignCenter)
        f = QFont("Segoe UI", font_size)
        self.label.setFont(f)
        self.label.setStyleSheet("color: white;")
        self.speaker = QLabel("", self.box)
        self.speaker.setStyleSheet("color: #9cd0ff; font-size: 13px;")
        lay = QVBoxLayout(self.box)
        lay.setContentsMargins(18, 8, 18, 8)
        lay.addWidget(self.speaker)
        lay.addWidget(self.label, 1)
        grip_row = QHBoxLayout()
        grip_row.addStretch(1)
        grip_row.addWidget(QSizeGrip(self.box))
        lay.addLayout(grip_row)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.box)
        self.resize(1000, 150)
        scr = self.screen().availableGeometry() if self.screen() else None
        if scr:
            self.move(scr.center().x() - 500, scr.bottom() - 190)

    def show_text(self, speaker: str, text: str) -> None:
        self.speaker.setText(speaker)
        self.label.setText(text)
        self.label.setLayoutDirection(Qt.RightToLeft if is_rtl(text) else Qt.LeftToRight)

    def mousePressEvent(self, e: QMouseEvent) -> None:
        if e.button() == Qt.LeftButton:
            self._drag = e.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        if self._drag is not None and e.buttons() & Qt.LeftButton:
            self.move(e.globalPosition().toPoint() - self._drag)

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        self._drag = None
