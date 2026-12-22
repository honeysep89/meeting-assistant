"""Export a meeting (minutes + transcript) to Word, PDF and Excel.

Arabic and Urdu are written right-to-left with proper letter shaping.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from xml.sax.saxutils import escape

from .config import LANGUAGES
from .minutes import fmt_time, tasks_by_person
from .storage import Meeting

_RTL_RE = re.compile(r"[\u0590-\u08FF\uFB1D-\uFDFF\uFE70-\uFEFF]")


def is_rtl(text: str) -> bool:
    """True when most letters are Arabic-script."""
    rtl = len(_RTL_RE.findall(text))
    latin = len(re.findall(r"[A-Za-z]", text))
    return rtl > 0 and rtl >= latin


def _sections(m: Meeting) -> dict:
    mins = m.minutes or {}
    return {
        "title": mins.get("title") or m.title,
        "summary": mins.get("summary", ""),
        "key_points": mins.get("key_points", []),
        "decisions": mins.get("decisions", []),
        "action_items": [a for _, tasks in tasks_by_person(mins) for a in tasks],   # person by person
        "me": mins.get("me", ""),
        "my_tasks": [a for a in mins.get("action_items") or [] if a.get("mine")],
        "open_questions": mins.get("open_questions", []),
        "next_meeting": mins.get("next_meeting", ""),
    }


def _participants(m: Meeting) -> str:
    names = sorted(set(m.speakers.get(s.speaker_key, f"Speaker {s.speaker_key}") for s in m.segments))
    return ", ".join(names)


def _invited(m: Meeting) -> str:
    return ", ".join(m.invitees)


def _date_line(m: Meeting) -> str:
    end = f" – {m.ended_at[11:16]}" if m.ended_at else ""
    return f"{m.started_at[:10]}  {m.started_at[11:16]}{end}"


# =============================================================== Word
def export_docx(m: Meeting, path: Path, include_transcript: bool = True) -> Path:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)
    rpr = st.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    fonts.set(qn("w:cs"), "Arial")

    def rtlize(par, text):
        if is_rtl(text):
            ppr = par._p.get_or_add_pPr()
            jc = ppr.find(qn("w:jc"))
            if jc is not None:
                ppr.remove(jc)
            ppr.append(OxmlElement("w:bidi"))  # schema order: bidi comes before jc
            par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            for run in par.runs:
                run._r.get_or_add_rPr().append(OxmlElement("w:rtl"))

    def para(text, style=None, bold=False, color=None, size=None):
        p = doc.add_paragraph(style=style)
        r = p.add_run(text)
        r.bold = bold
        if color:
            r.font.color.rgb = RGBColor(*color)
        if size:
            r.font.size = Pt(size)
        rtlize(p, text)
        return p

    def task_table(tasks, titles, keys):
        t = doc.add_table(rows=1, cols=len(titles) + 1)
        t.style = "Light Grid Accent 1"
        for c, txt in zip(t.rows[0].cells, ("#", *titles)):
            c.text = txt
        for i, a in enumerate(tasks, 1):
            for c, txt in zip(t.add_row().cells, (str(i), *(a.get(k, "") for k in keys))):
                c.text = txt
                rtlize(c.paragraphs[0], txt)

    sec = _sections(m)
    h = doc.add_heading(sec["title"], level=0)
    rtlize(h, sec["title"])
    para(f"Date: {_date_line(m)}", color=(90, 90, 90))
    para(f"Participants: {_participants(m)}", color=(90, 90, 90))
    if m.invitees:
        para(f"Invited: {_invited(m)}", color=(90, 90, 90))

    if m.minutes:
        if sec["my_tasks"]:
            doc.add_heading(f"Tasks for {sec['me']}", level=1)
            task_table(sec["my_tasks"], ("Task", "Asked by", "Deadline"), ("task", "assigned_by", "deadline"))
        doc.add_heading("Summary", level=1)
        para(sec["summary"])
        for label, key in (("Key points", "key_points"), ("Decisions", "decisions"),
                           ("Open questions and risks", "open_questions")):
            if sec[key]:
                doc.add_heading(label, level=1)
                for item in sec[key]:
                    para(item, style="List Bullet")
        if sec["action_items"]:
            doc.add_heading("Action items", level=1)
            task_table(sec["action_items"], ("Action", "Owner", "Deadline"), ("task", "owner", "deadline"))
        if sec["next_meeting"]:
            doc.add_heading("Next meeting", level=1)
            para(sec["next_meeting"])
    if m.notes.strip():
        doc.add_heading("My notes", level=1)
        for line in m.notes.strip().splitlines():
            para(line)

    if include_transcript and m.segments:
        doc.add_page_break()
        doc.add_heading("Transcript", level=1)
        for s in m.segments:
            who = m.speakers.get(s.speaker_key, f"Speaker {s.speaker_key}")
            para(f"{fmt_time(s.start)}  {who}", bold=True, size=9, color=(31, 78, 121))
            para(s.text)
            for lang, tr in s.translations.items():
                para(f"{LANGUAGES[lang]['name']}: {tr}" if not is_rtl(tr) else tr,
                     color=(100, 100, 100), size=10)
    doc.save(str(path))
    return path


# =============================================================== PDF
_FONT_CANDIDATES = [  # (regular, bold) – first one that can draw Arabic *and* Urdu wins
    (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialbd.ttf"),
    (r"C:\Windows\Fonts\tahoma.ttf", r"C:\Windows\Fonts\tahomabd.ttf"),
    (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf"),
    ("/usr/share/fonts/truetype/freefont/FreeSerif.ttf", "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
]
_COVERAGE_SAMPLE = "مرحبا لازم نرقي ہمیں مہینے کے آخر ٹڈڑں گ ے"


def _covers(path: str) -> bool:
    import arabic_reshaper
    from reportlab.pdfbase.ttfonts import TTFont

    try:
        cmap = TTFont("probe", path).face.charToGlyph
    except Exception:
        return False
    text = _COVERAGE_SAMPLE + arabic_reshaper.reshape(_COVERAGE_SAMPLE)
    return all(ord(c) in cmap for c in text if not c.isspace())


def _register_fonts() -> tuple[str, str]:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    if "MA-Regular" in pdfmetrics.getRegisteredFontNames():
        return "MA-Regular", "MA-Bold"
    present = [(r, b) for r, b in _FONT_CANDIDATES if os.path.exists(r)]
    if not present:
        return "Helvetica", "Helvetica-Bold"
    reg, bold = next(((r, b) for r, b in present if _covers(r)), present[0])
    pdfmetrics.registerFont(TTFont("MA-Regular", reg))
    pdfmetrics.registerFont(TTFont("MA-Bold", bold if os.path.exists(bold) else reg))
    return "MA-Regular", "MA-Bold"


def _has_arabic(text: str) -> bool:
    return bool(_RTL_RE.search(text))


def _visual_lines(text: str, font: str, size: float, width: float, rtl: bool = True) -> list[str]:
    """Wrap logical RTL text to the width, then reorder/shape each line for display."""
    import arabic_reshaper
    from bidi import get_display
    from reportlab.pdfbase.pdfmetrics import stringWidth

    lines, cur = [], []
    for word in text.split():
        trial = " ".join(cur + [word])
        if cur and stringWidth(arabic_reshaper.reshape(trial), font, size) > width:
            lines.append(" ".join(cur))
            cur = [word]
        else:
            cur.append(word)
    if cur:
        lines.append(" ".join(cur))
    base = "R" if rtl else "L"
    return [get_display(arabic_reshaper.reshape(ln), base_dir=base) for ln in lines]


def export_pdf(m: Meeting, path: Path, include_transcript: bool = True) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    reg, bold = _register_fonts()
    width = A4[0] - 36 * mm
    styles = {
        "title": ParagraphStyle("t", fontName=bold, fontSize=18, leading=24, spaceAfter=6),
        "h": ParagraphStyle("h", fontName=bold, fontSize=13, leading=18, spaceBefore=10, spaceAfter=4,
                            textColor=colors.HexColor("#1F4E79")),
        "body": ParagraphStyle("b", fontName=reg, fontSize=10.5, leading=15),
        "meta": ParagraphStyle("m", fontName=reg, fontSize=9.5, leading=13, textColor=colors.grey),
        "who": ParagraphStyle("w", fontName=bold, fontSize=8.5, leading=11, spaceBefore=6,
                              textColor=colors.HexColor("#1F4E79")),
        "tr": ParagraphStyle("tr", fontName=reg, fontSize=9.5, leading=13, textColor=colors.HexColor("#555555")),
        "cell": ParagraphStyle("c", fontName=reg, fontSize=9, leading=12),
    }

    def P(text: str, style: str, bullet: bool = False, w: float = width) -> Paragraph:
        st = styles[style]
        if _has_arabic(text):  # shape letters and order words; align by the main script
            rtl = is_rtl(text)
            st = ParagraphStyle(st.name + ("r" if rtl else "m"), parent=st, alignment=TA_RIGHT if rtl else TA_LEFT)
            lines = _visual_lines(text, st.fontName, st.fontSize, w - 12, rtl)
            html = "<br/>".join(escape(ln) for ln in lines)
            if bullet:
                html = html + " •" if rtl else "• " + html
        else:
            st = ParagraphStyle(st.name + "l", parent=st, alignment=TA_LEFT)
            html = ("• " if bullet else "") + escape(text)
        return Paragraph(html, st)

    def task_table(tasks, titles, keys):
        cw = [8 * mm, width * 0.52, width * 0.2, width * 0.28 - 8 * mm]
        data = [[P(h, "cell") for h in ("#", *titles)]]
        data += [[P(str(i), "cell"), *(P(a.get(k, ""), "cell", w=w) for k, w in zip(keys, cw[1:]))]
                 for i, a in enumerate(tasks, 1)]
        t = Table(data, colWidths=cw, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDEBF7")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9DC3E6")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        return t

    sec = _sections(m)
    story = [P(sec["title"], "title"), P(f"Date: {_date_line(m)}", "meta"),
             P(f"Participants: {_participants(m)}", "meta")]
    if m.invitees:
        story.append(P(f"Invited: {_invited(m)}", "meta"))
    story.append(Spacer(1, 6))
    if m.minutes:
        if sec["my_tasks"]:
            story += [P(f"Tasks for {sec['me']}", "h"),
                      task_table(sec["my_tasks"], ("Task", "Asked by", "Deadline"), ("task", "assigned_by", "deadline"))]
        story += [P("Summary", "h"), P(sec["summary"], "body")]
        for label, key in (("Key points", "key_points"), ("Decisions", "decisions"),
                           ("Open questions and risks", "open_questions")):
            if sec[key]:
                story.append(P(label, "h"))
                story += [P(i, "body", bullet=True) for i in sec[key]]
        if sec["action_items"]:
            story.append(P("Action items", "h"))
            story.append(task_table(sec["action_items"], ("Action", "Owner", "Deadline"), ("task", "owner", "deadline")))
        if sec["next_meeting"]:
            story += [P("Next meeting", "h"), P(sec["next_meeting"], "body")]
    if m.notes.strip():
        story.append(P("My notes", "h"))
        story += [P(ln, "body") for ln in m.notes.strip().splitlines() if ln.strip()]
    if include_transcript and m.segments:
        story += [PageBreak(), P("Transcript", "h")]
        for s in m.segments:
            who = m.speakers.get(s.speaker_key, f"Speaker {s.speaker_key}")
            story += [P(f"{fmt_time(s.start)}  {who}", "who"), P(s.text, "body")]
            story += [P(tr, "tr") for tr in s.translations.values() if tr]
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm, title=sec["title"])
    doc.build(story)
    return path


# =============================================================== Excel
def export_xlsx(m: Meeting, path: Path) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    head_font, head_fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F4E79")

    def header(ws, cols, widths):
        ws.append(cols)
        for c, w in zip(ws[1], widths):
            c.font, c.fill = head_font, head_fill
            ws.column_dimensions[c.column_letter].width = w
        ws.freeze_panes = "A2"

    def align(ws):
        for row in ws.iter_rows(min_row=2):
            for c in row:
                v = str(c.value or "")
                c.alignment = Alignment(wrap_text=True, vertical="top",
                                        horizontal="right" if is_rtl(v) else "left",
                                        readingOrder=2 if is_rtl(v) else 1)

    sec = _sections(m)
    ws = wb.active
    ws.title = "Summary"
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 18, 100
    rows = [("Title", sec["title"]), ("Date", _date_line(m)), ("Participants", _participants(m)),
            ("Invited", _invited(m)),
            ("Summary", sec["summary"]), ("Key points", "\n".join(f"• {k}" for k in sec["key_points"])),
            ("Decisions", "\n".join(f"• {d}" for d in sec["decisions"])),
            ("Open questions", "\n".join(f"• {q}" for q in sec["open_questions"])),
            ("Next meeting", sec["next_meeting"]), ("My notes", m.notes)]
    for k, v in rows:
        ws.append([k, v])
    for row in ws.iter_rows():
        row[0].font = Font(bold=True)
        v = str(row[1].value or "")
        row[1].alignment = Alignment(wrap_text=True, vertical="top",
                                     horizontal="right" if is_rtl(v) else "left")

    if sec["my_tasks"]:
        ws = wb.create_sheet("My tasks")
        header(ws, ["#", "Task", "Asked by", "Deadline", "Status"], [5, 70, 22, 26, 14])
        for i, a in enumerate(sec["my_tasks"], 1):
            ws.append([i, a.get("task", ""), a.get("assigned_by", ""), a.get("deadline", ""), "Open"])
        align(ws)

    ws = wb.create_sheet("Action items")
    header(ws, ["#", "Action", "Owner", "Deadline", "Status"], [5, 70, 22, 26, 14])
    for i, a in enumerate(sec["action_items"], 1):
        ws.append([i, a.get("task", ""), a.get("owner", ""), a.get("deadline", ""), "Open"])
    align(ws)

    ws = wb.create_sheet("Decisions")
    header(ws, ["#", "Decision"], [5, 110])
    for i, d in enumerate(sec["decisions"], 1):
        ws.append([i, d])
    align(ws)

    ws = wb.create_sheet("Transcript")
    langs = sorted({k for s in m.segments for k in s.translations})
    header(ws, ["Time", "Speaker", "Language", "Original"] + [LANGUAGES[l]["name"] for l in langs],
           [10, 18, 10, 70] + [70] * len(langs))
    for s in m.segments:
        ws.append([fmt_time(s.start), m.speakers.get(s.speaker_key, f"Speaker {s.speaker_key}"),
                   LANGUAGES.get(s.lang, {"name": s.lang})["name"], s.text]
                  + [s.translations.get(l, "") for l in langs])
    align(ws)
    wb.save(str(path))
    return path


def safe_filename(title: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", title).strip() or "meeting"
    return name[:80]
