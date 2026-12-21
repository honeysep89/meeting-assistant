"""Outlook calendar reading, with a fake Outlook object model."""
from datetime import date, datetime, timedelta, timezone

from meeting_assistant import outlook
from meeting_assistant.storage import Store
from tests.test_export import meeting

DAY = date(2026, 12, 21)


def at(h, m=0, d=DAY):
    # pywin32 hands back local times labelled as UTC
    return datetime(d.year, d.month, d.day, h, m, tzinfo=timezone.utc)


class Recip:
    def __init__(self, name, typ=1, status=3, smtp=""):
        self.Name, self.Type, self.MeetingResponseStatus, self.Address = name, typ, status, smtp
        self.AddressEntry = self

    def GetExchangeUser(self):
        return None


class Coll:
    def __init__(self, items):
        self.items = list(items)
        self.Count = len(self.items)

    def Item(self, i):
        return self.items[i - 1]

    def Sort(self, key, desc=False):
        self.items.sort(key=lambda x: x.Start, reverse=desc)

    def Restrict(self, f):
        want = f.endswith("True")
        return Coll([x for x in self.items if x.IsRecurring == want])


class Appt:
    def __init__(self, subject, start, end, recips=(), organizer="Ahmed Al-Qahtani", location="", body="",
                 recurring=False, days=()):
        self.Subject, self.Start, self.End, self.Location, self.Body = subject, start, end, location, body
        self.Organizer, self.Recipients, self.IsRecurring, self.days = organizer, Coll(recips), recurring, days

    def GetRecurrencePattern(self):
        appt = self

        class Pat:
            StartTime = appt.Start

            def GetOccurrence(self, when):
                if when.date() not in appt.days:
                    raise Exception("no occurrence")
                dur = appt.End - appt.Start
                return Appt(appt.Subject, when.replace(tzinfo=timezone.utc), when.replace(tzinfo=timezone.utc) + dur,
                            appt.Recipients.items, appt.Organizer, appt.Location)
        return Pat()


class FakeOutlook:
    def __init__(self, appts):
        self.appts = appts

    def GetNamespace(self, _):
        return self

    def GetDefaultFolder(self, n):
        assert n == outlook.OL_FOLDER_CALENDAR
        self.Items = Coll(self.appts)
        return self


def fake():
    team = [Recip("Ahmed Al-Qahtani"), Recip("Sara Khan", smtp="sara@corp.sa"), Recip("Room 3", typ=3),
            Recip("Omar", typ=2), Recip("Faisal", status=4)]
    return FakeOutlook([
        Appt("Firewall upgrade review", at(10), at(11), team, body="Join on Microsoft Teams https://teams.microsoft.com/l/x"),
        Appt("Old meeting", at(9, d=DAY - timedelta(days=30)), at(10, d=DAY - timedelta(days=30))),
        Appt("Tomorrow", at(9, d=DAY + timedelta(days=1)), at(10, d=DAY + timedelta(days=1))),
        Appt("Weekly SOC sync", at(8, d=date(2026, 1, 4)), at(8, 30, d=date(2026, 1, 4)), team[:2], recurring=True,
             days={DAY}),
        Appt("Monthly vendor call", at(14, d=date(2026, 1, 1)), at(15, d=date(2026, 1, 1)), recurring=True, days=set()),
    ])


def test_meetings_for_day():
    ms = outlook.meetings_for(DAY, outlook=fake())
    assert [m.subject for m in ms] == ["Weekly SOC sync", "Firewall upgrade review"]
    fw = ms[1]
    assert fw.start == datetime(2026, 12, 21, 10, 0) and fw.start.tzinfo is None
    assert fw.online and fw.people == ["Ahmed Al-Qahtani", "Sara Khan", "Omar"]  # room + decliner left out
    assert [a.email for a in fw.attendees if a.email] == ["sara@corp.sa"]
    assert ms[0].start == datetime(2026, 12, 21, 8, 0)


def test_current_meeting():
    ms = outlook.meetings_for(DAY, outlook=fake())
    assert outlook.current_meeting(ms, datetime(2026, 12, 21, 9, 50)).subject == "Firewall upgrade review"
    assert outlook.current_meeting(ms, datetime(2026, 12, 21, 8, 10)).subject == "Weekly SOC sync"
    assert outlook.current_meeting(ms, datetime(2026, 12, 21, 12, 0)) is None


def test_no_outlook_is_harmless():
    assert outlook.meetings_for(DAY) == []  # not Windows / no Outlook: empty, no exception

    class Broken:
        def GetNamespace(self, _):
            raise RuntimeError("new Outlook has no COM")
    assert outlook.meetings_for(DAY, outlook=Broken()) == []


def test_calendar_stored_searchable_and_used():
    st = Store()
    mid = st.create_meeting("Firewall upgrade review", "both")
    cal = outlook.meetings_for(DAY, outlook=fake())[1].to_dict()
    st.set_calendar(mid, cal)
    st.save()
    m = Store().get_meeting(mid)
    assert m.invitees == ["Ahmed Al-Qahtani", "Sara Khan", "Omar"]
    assert any(h["meeting_id"] == mid for h in st.search("Omar"))


def test_minutes_prompt_and_exports_mention_invitees(tmp_path):
    from meeting_assistant.export import export_docx, export_xlsx
    m = meeting()
    m.calendar = outlook.meetings_for(DAY, outlook=fake())[1].to_dict()
    import zipfile
    from openpyxl import load_workbook
    export_docx(m, tmp_path / "a.docx")
    assert "Invited: Ahmed Al-Qahtani, Sara Khan, Omar" in zipfile.ZipFile(tmp_path / "a.docx").read(
        "word/document.xml").decode()
    export_xlsx(m, tmp_path / "a.xlsx")
    assert load_workbook(tmp_path / "a.xlsx")["Summary"]["B4"].value == "Ahmed Al-Qahtani, Sara Khan, Omar"
