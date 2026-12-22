"""AI meeting minutes with a local LLM served by Ollama (free, offline).

Default model: qwen3:8b (good Arabic + English + Urdu, fits an 8 GB GPU at Q4).
Long meetings are summarised in parts first, then merged.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta

import requests

from .config import LANGUAGES, Settings
from .storage import Meeting

log = logging.getLogger(__name__)

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "key_points": {"type": "array", "items": {"type": "string"}},
        "decisions": {"type": "array", "items": {"type": "string"}},
        "action_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"task": {"type": "string"}, "owner": {"type": "string"},
                               "assigned_by": {"type": "string"}, "deadline": {"type": "string"}},
                "required": ["task", "owner", "assigned_by", "deadline"],
            },
        },
        "open_questions": {"type": "array", "items": {"type": "string"}},
        "next_meeting": {"type": "string"},
    },
    "required": ["title", "summary", "key_points", "decisions", "action_items", "open_questions", "next_meeting"],
}

SYSTEM = """You are an expert meeting secretary for IT, networking and cybersecurity meetings in Saudi Arabia.
The transcript comes from automatic speech recognition of Saudi/Gulf Arabic and English, so it can contain
recognition mistakes; infer the intended meaning, especially for technical terms (VLAN, firewall, SOC, SIEM, MFA…).
Arabic lines include an English translation after "=>".

Rules:
- Write every field in {language}. Keep technical terms, product names and acronyms in English.
- Use only information from the transcript. Do not invent facts, names or dates.
- summary: 3-6 sentences on purpose, main discussion and outcome.
- decisions: things that were agreed or approved.
- action_items: every task somebody was asked to do or offered to do. Go through the transcript line by line and
  leave none out. Combine lines about the same task into one item, and give two different tasks two items.
  owner = the person who has to do it, exactly as named in the participants list when they are in it (never the person
  who asked for it). "You" or an order without a name means the person being talked to: look at who answers next.
  "I will…" makes the speaker the owner. Write "Everyone" when the whole group must do it, "Unassigned" if unclear.
  assigned_by = who asked for it, the owner's own name if they offered, or "" if unclear. deadline = as stated (e.g. "next Sunday", "end of Q1"); if the meeting date
  lets you resolve it, add the date in brackets, e.g. "next Sunday (2026-12-27)". Use "Not set" if none.
- open_questions: unresolved issues or risks raised.
- next_meeting: date/time of a follow-up meeting if mentioned, else "".
- title: a short descriptive meeting title.
"""

MERGE_HINT = ("These are partial notes from consecutive parts of ONE meeting. Merge them into a single set of "
              "minutes: remove duplicates, keep every decision and action item.")


def fmt_time(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def transcript_lines(m: Meeting) -> list[str]:
    lines = []
    for s in m.segments:
        who = m.speakers.get(s.speaker_key, f"Speaker {s.speaker_key}")
        line = f"[{fmt_time(s.start)}] {who}: {s.text}"
        if s.lang != "en" and s.translations.get("en"):
            line += f"  => {s.translations['en']}"
        lines.append(line)
    return lines


def _chunks(lines: list[str], max_chars: int) -> list[str]:
    out, cur, size = [], [], 0
    for ln in lines:
        if size + len(ln) > max_chars and cur:
            out.append("\n".join(cur))
            cur, size = [], 0
        cur.append(ln)
        size += len(ln) + 1
    if cur:
        out.append("\n".join(cur))
    return out


EVERYONE = {"everyone", "everybody", "all", "all participants", "the team", "whole team", "الجميع", "الكل", "سب", "تمام"}


def my_names(settings: Settings) -> list[str]:
    """The user's name first, then the other ways people address them."""
    names = [settings.my_name, *re.split(r"[,،;\n]", settings.my_other_names)] if settings.my_name else []
    return list(dict.fromkeys(n.strip() for n in names if n.strip()))


def mark_mine(minutes: dict, names: list[str]) -> dict:
    """Marks the tasks the user has to do (action_items[].mine), including those meant for everyone,
    and writes the user's name the same way everywhere."""
    minutes["me"] = names[0] if names else ""
    known = {n.casefold() for n in names}
    for a in minutes.get("action_items") or []:
        parts = [p.strip() for p in re.split(r"\s*(?:[,،;/&+]|\band\b|\sو\s|\sاور\s)\s*", a.get("owner", "")) if p.strip()]
        if names:
            parts = [names[0] if p.casefold() in known else p for p in parts]
            if names[0] in parts:
                a["owner"] = ", ".join(dict.fromkeys(parts))
            if a.get("assigned_by", "").strip().casefold() in known:
                a["assigned_by"] = names[0]
        a["mine"] = bool(names) and any(p == names[0] or p.casefold() in EVERYONE for p in parts)
    return minutes


def tasks_by_person(minutes: dict) -> list[tuple[str, list[dict]]]:
    """Every person with their tasks: the user first, tasks without an owner last."""
    groups: dict[str, list[dict]] = {}
    for a in minutes.get("action_items") or []:
        groups.setdefault(a.get("owner", "").strip() or "Unassigned", []).append(a)
    me = minutes.get("me", "")
    return sorted(groups.items(), key=lambda g: (g[0] != me if me else True, g[0].casefold() == "unassigned"))


def next_days(started_at: str, days: int = 14) -> str:
    """Weekdays with dates: language models are bad at working out the date of "next Sunday"."""
    try:
        first = datetime.fromisoformat(started_at)
    except ValueError:
        return ""
    return ", ".join(f"{first + timedelta(days=i):%a %Y-%m-%d}" for i in range(1, days + 1))


class OllamaError(RuntimeError):
    pass


class MinutesWriter:
    def __init__(self, settings: Settings):
        self.s = settings

    def check(self) -> tuple[bool, str]:
        try:
            r = requests.get(f"{self.s.ollama_url}/api/tags", timeout=3)
            r.raise_for_status()
            names = [m["name"] for m in r.json().get("models", [])]
        except Exception:
            return False, ("Ollama is not running. Install it from ollama.com (free), then run:\n"
                           f"    ollama pull {self.s.llm_model}")
        want = self.s.llm_model if ":" in self.s.llm_model else self.s.llm_model + ":latest"
        if want not in names:
            return False, f"Model {self.s.llm_model} is not installed. Open a terminal and run:\n    ollama pull {self.s.llm_model}"
        return True, "ok"

    def _chat(self, user: str, language: str) -> dict:
        body = {
            "model": self.s.llm_model,
            "messages": [{"role": "system", "content": SYSTEM.format(language=language)},
                         {"role": "user", "content": user}],
            "stream": False,
            "think": False,
            "format": SCHEMA,
            "keep_alive": "2m",
            "options": {"temperature": 0.2, "num_ctx": 16384},
        }
        try:
            r = requests.post(f"{self.s.ollama_url}/api/chat", json=body, timeout=1800)
        except requests.RequestException as e:
            raise OllamaError(f"Could not reach Ollama: {e}") from e
        if r.status_code == 400 and "think" in r.text:
            body.pop("think")  # model without a thinking switch
            r = requests.post(f"{self.s.ollama_url}/api/chat", json=body, timeout=1800)
        if r.status_code != 200:
            raise OllamaError(f"Ollama error {r.status_code}: {r.text[:300]}")
        content = r.json()["message"]["content"]
        try:
            return json.loads(content)
        except ValueError as e:
            raise OllamaError("The model returned invalid JSON; try again or choose a larger model.") from e

    def write(self, meeting: Meeting, progress=lambda s: None) -> dict:
        ok, msg = self.check()
        if not ok:
            raise OllamaError(msg)
        language = LANGUAGES.get(self.s.minutes_language, LANGUAGES["en"])["name"]
        lines = transcript_lines(meeting)
        if not lines:
            raise OllamaError("This meeting has no transcript yet.")
        date = meeting.started_at[:10]
        try:
            weekday = datetime.fromisoformat(meeting.started_at).strftime("%A")
        except ValueError:
            weekday = ""
        speakers = ", ".join(sorted(set(meeting.speakers.values()))) or "unknown"
        header = (f"Meeting date: {date} ({weekday}). Working week in Saudi Arabia is Sunday-Thursday.\n"
                  f"Dates after the meeting (copy dates from here): {next_days(meeting.started_at)}.\n"
                  f"Participants (speaker labels): {speakers}\nCurrent title: {meeting.title}\n")
        names = my_names(self.s)
        if meeting.me and meeting.me not in names:      # the name was changed after this meeting
            names = [meeting.me, *names]
        elif meeting.me:
            names = [meeting.me, *(n for n in names if n != meeting.me)]
        if names:
            header += f"The user of this app is {names[0]}"
            if names[1:]:
                header += f", also called {', '.join(names[1:])}"
            header += (f". They want to know exactly what they have to do. Write \"{names[0]}\" as the owner of "
                       "each of their tasks, also when someone gives them a task by another of their names.\n")
        if meeting.calendar:
            cal = meeting.calendar
            header += (f"Calendar invitation: \"{cal.get('subject', '')}\" organised by {cal.get('organizer') or 'unknown'}.\n"
                       f"Invited: {', '.join(meeting.invitees) or 'unknown'}.\n"
                       "Speakers still called 'Speaker N' are unidentified; when the transcript makes clear who an "
                       "invitee is (e.g. they are addressed by name), use that name as the owner of their tasks.\n")
        if meeting.notes.strip():
            header += f"Notes typed by the user during the meeting:\n{meeting.notes.strip()}\n"
        parts = _chunks(lines, 20000)
        if len(parts) == 1:
            progress("Writing minutes…")
            minutes = self._chat(header + "\nTranscript:\n" + parts[0], language)
            if len(lines) > 10 and not any(minutes.get(k) for k in ("key_points", "decisions", "action_items")):
                log.warning("the model left every list empty; asking once more")
                minutes = self._chat(header + "\nTranscript:\n" + parts[0], language)
        else:
            partials = []
            for i, p in enumerate(parts, 1):
                progress(f"Summarising part {i} of {len(parts)}…")
                partials.append(self._chat(header + f"\nTranscript part {i}/{len(parts)}:\n" + p, language))
            progress("Merging parts…")
            minutes = self._chat(header + "\n" + MERGE_HINT + "\n" +
                                 json.dumps(partials, ensure_ascii=False), language)
        mark_mine(minutes, names)
        minutes["generated_at"] = datetime.now().isoformat(timespec="seconds")
        minutes["model"] = self.s.llm_model
        minutes["language"] = self.s.minutes_language
        return minutes
