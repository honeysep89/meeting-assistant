import zipfile

from openpyxl import load_workbook

from meeting_assistant.export import export_docx, export_pdf, export_xlsx, is_rtl, safe_filename
from meeting_assistant.storage import Meeting, Segment

MINUTES = {
    "title": "ترقية الشبكة – Network upgrade",
    "summary": "ناقش الفريق ترقية جدار الحماية FortiGate وخطة نقل الـ VLAN. " * 4,
    "key_points": ["Firewall firmware is two versions behind", "نحتاج نافذة صيانة يوم الجمعة"],
    "decisions": ["Approve FortiGate 600E upgrade"],
    "action_items": [{"task": "Prepare change request", "owner": "Ahmed", "deadline": "Thursday (2026-12-24)"},
                     {"task": "تحديث مخطط الشبكة", "owner": "Sara", "deadline": "Not set"}],
    "open_questions": ["Do we need a second ISP?"],
    "next_meeting": "Sunday 10:00",
}


def meeting(minutes=MINUTES):
    segs = [
        Segment(0, 0, 4, 1, "ar", "لازم نرقي الفايروول قبل نهاية الشهر",
                {"en": "We must upgrade the firewall before the end of the month",
                 "ur": "ہمیں مہینے کے آخر سے پہلے فائر وال کو اپ گریڈ کرنا ہوگا"}),
        Segment(1, 65, 70, 2, "en", "I will configure the VLANs on Sunday & test <QoS>",
                {"ar": "سأقوم بتكوين شبكات VLAN يوم الأحد", "ur": "میں اتوار کو VLAN ترتیب دوں گا"}),
    ] * 30
    return Meeting(1, "Network upgrade", "2026-12-20T10:00:00", "2026-12-20T11:00:00", "both",
                   minutes, "Remember: budget approval", {1: "Ahmed", 2: "Sara"}, segs)


def test_is_rtl():
    assert is_rtl("مرحبا بكم") and is_rtl("ہمیں VLAN چاہیے") and not is_rtl("Configure the VLAN")


def test_docx(tmp_path):
    p = export_docx(meeting(), tmp_path / "m.docx")
    xml = zipfile.ZipFile(p).read("word/document.xml").decode()
    assert "<w:bidi/>" in xml and "Prepare change request" in xml and "ہمیں" in xml
    assert "&lt;QoS&gt;" in xml


def test_pdf(tmp_path):
    p = export_pdf(meeting(), tmp_path / "m.pdf")
    data = p.read_bytes()
    assert data.startswith(b"%PDF") and len(data) > 5000
    p2 = export_pdf(meeting(minutes=None), tmp_path / "n.pdf")
    assert p2.exists()


def test_xlsx(tmp_path):
    p = export_xlsx(meeting(), tmp_path / "m.xlsx")
    wb = load_workbook(p)
    assert wb.sheetnames == ["Summary", "Action items", "Decisions", "Transcript"]
    ai = wb["Action items"]
    assert ai["B2"].value == "Prepare change request" and ai["C3"].value == "Sara"
    tr = wb["Transcript"]
    assert tr["A3"].value == "00:01:05" and tr["B2"].value == "Ahmed"
    assert tr.max_row == 61


def test_safe_filename():
    assert safe_filename('a/b:c*?"<>|') == "abc"
    assert safe_filename("") == "meeting"
