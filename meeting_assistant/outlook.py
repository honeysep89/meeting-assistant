"""Read today's meetings from the classic Outlook desktop app (Windows, COM).

No sign-in and no internet: Outlook already has the calendar on this PC. Used to fill in the
meeting title and to offer the invited people as speaker names.

Works with classic Outlook (Microsoft 365 / Office 2016+). The "new Outlook" has no COM
interface; then, and on any error, the functions return an empty list and the app carries on.
"""
from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta

log = logging.getLogger(__name__)

OL_FOLDER_CALENDAR = 9
OL_RESOURCE = 3  # Recipient.Type for rooms / equipment
OL_RESPONSE_DECLINED = 4


@dataclass
class Attendee:
    name: str
    email: str = ""
    optional: bool = False
    declined: bool = False


@dataclass
class CalendarMeeting:
    subject: str
    start: datetime
    end: datetime
    location: str = ""
    organizer: str = ""
    attendees: list[Attendee] = field(default_factory=list)
    online: bool = False

    @property
    def people(self) -> list[str]:
        """Organizer + invitees who did not decline, without duplicates, in invitation order."""
        names, seen = [], set()
        for n in [self.organizer] + [a.name for a in self.attendees if not a.declined]:
            key = n.strip().lower()
            if n.strip() and key not in seen:
                seen.add(key)
                names.append(n.strip())
        return names

    def label(self) -> str:
        return f"{self.start:%H:%M}–{self.end:%H:%M}  {self.subject}  ({len(self.people)} people)"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["start"], d["end"] = self.start.isoformat(timespec="minutes"), self.end.isoformat(timespec="minutes")
        return d


def _naive(dt) -> datetime:
    """pywin32 returns Outlook's local times with a misleading UTC tzinfo; drop it."""
    return datetime(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)


def _clean_name(name: str) -> str:
    name = (name or "").strip().strip("'\"")
    return name.split("<")[0].strip() if "<" in name else name


def _email(recipient) -> str:
    try:
        entry = recipient.AddressEntry
        user = entry.GetExchangeUser()
        if user is not None and user.PrimarySmtpAddress:
            return str(user.PrimarySmtpAddress)
        addr = str(recipient.Address or "")
        return addr if "@" in addr else ""
    except Exception:
        return ""


def _to_meeting(item) -> CalendarMeeting:
    attendees = []
    try:
        organizer = _clean_name(str(item.Organizer or ""))
    except Exception:
        organizer = ""
    try:
        recips = item.Recipients
        for i in range(1, int(recips.Count) + 1):
            r = recips.Item(i)
            if int(r.Type) == OL_RESOURCE:
                continue
            name = _clean_name(str(r.Name or ""))
            if not name:
                continue
            attendees.append(Attendee(name=name, email=_email(r), optional=int(r.Type) == 2,
                                      declined=int(getattr(r, "MeetingResponseStatus", 0) or 0) == OL_RESPONSE_DECLINED))
    except Exception as e:  # Outlook security prompt refused, or no recipients
        log.info("could not read attendees: %s", e)
    location = str(getattr(item, "Location", "") or "")
    try:
        body = str(item.Body or "")[:4000]
    except Exception:
        body = ""
    online = any(k in (location + body).lower() for k in ("teams.microsoft.com", "zoom.us", "microsoft teams"))
    return CalendarMeeting(subject=str(item.Subject or "").strip() or "(no subject)", start=_naive(item.Start),
                           end=_naive(item.End), location=location, organizer=organizer,
                           attendees=attendees, online=online)


def _connect():
    if os.name != "nt":
        raise OSError("Outlook is only available on Windows")
    import pythoncom
    import win32com.client

    pythoncom.CoInitialize()
    try:
        return win32com.client.GetActiveObject("Outlook.Application")
    except Exception:
        return win32com.client.Dispatch("Outlook.Application")  # starts Outlook in the background


def meetings_for(day: date | None = None, outlook=None) -> list[CalendarMeeting]:
    """All meetings on ``day`` (default today), sorted by start time. [] if Outlook is unavailable.

    Date filters in Outlook depend on the Windows region settings (Saudi PCs may use the Hijri
    calendar), so no date strings are used: single meetings are scanned newest-first, and
    recurring series are asked directly for their occurrence on that day.
    """
    day = day or date.today()
    lo, hi = datetime.combine(day, datetime.min.time()), datetime.combine(day + timedelta(days=1), datetime.min.time())
    try:
        app = outlook or _connect()
        items = app.GetNamespace("MAPI").GetDefaultFolder(OL_FOLDER_CALENDAR).Items
    except Exception as e:
        log.info("Outlook calendar not available: %s", e)
        return []
    found: list[CalendarMeeting] = []
    try:
        single = items.Restrict("[IsRecurring] = False")
        single.Sort("[Start]", True)  # newest first
        for i in range(1, int(single.Count) + 1):
            it = single.Item(i)
            start = _naive(it.Start)
            if start >= hi:
                continue
            if start < lo - timedelta(days=1):
                break
            if _naive(it.End) > lo:
                found.append(_to_meeting(it))
    except Exception as e:
        log.info("reading single meetings failed: %s", e)
    try:
        series = items.Restrict("[IsRecurring] = True")
        for i in range(1, int(series.Count) + 1):
            it = series.Item(i)
            try:
                pat = it.GetRecurrencePattern()
                t = _naive(pat.StartTime)
                occ = pat.GetOccurrence(datetime.combine(day, t.time()))
            except Exception:
                continue  # no occurrence that day (or it was moved/deleted)
            found.append(_to_meeting(occ))
    except Exception as e:
        log.info("reading recurring meetings failed: %s", e)
    found.sort(key=lambda m: m.start)
    return found


def current_meeting(meetings: list[CalendarMeeting], now: datetime | None = None,
                    early_min: int = 15) -> CalendarMeeting | None:
    """The meeting happening now (or starting within ``early_min`` minutes); the latest-started wins."""
    now = now or datetime.now()
    live = [m for m in meetings if m.start - timedelta(minutes=early_min) <= now < m.end]
    return max(live, key=lambda m: m.start) if live else None
