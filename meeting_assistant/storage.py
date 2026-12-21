"""Encrypted, searchable meeting history.

The SQLite database is kept in memory while the app runs and written to disk as one
AES-256-GCM encrypted file (meetings.db.enc). Nothing is stored unencrypted on disk.
Full-text search uses SQLite FTS5, which handles Arabic, English and Urdu.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from . import crypto
from .config import app_home

SCHEMA = """
CREATE TABLE IF NOT EXISTS meetings (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    source TEXT,
    minutes_json TEXT,
    notes TEXT DEFAULT '',
    calendar_json TEXT
);
CREATE TABLE IF NOT EXISTS speakers (
    meeting_id INTEGER NOT NULL,
    speaker_key INTEGER NOT NULL,
    name TEXT NOT NULL,
    embedding BLOB,
    PRIMARY KEY (meeting_id, speaker_key)
);
CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY,
    meeting_id INTEGER NOT NULL,
    idx INTEGER NOT NULL,
    start REAL NOT NULL,
    end REAL NOT NULL,
    speaker_key INTEGER,
    lang TEXT,
    text TEXT NOT NULL,
    translations TEXT DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS seg_meeting ON segments(meeting_id, idx);
CREATE TABLE IF NOT EXISTS voices (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    embedding BLOB NOT NULL,
    samples INTEGER DEFAULT 1
);
CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(
    body, meeting_id UNINDEXED, segment_id UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 2'
);
"""


@dataclass
class Segment:
    idx: int
    start: float
    end: float
    speaker_key: int | None
    lang: str
    text: str
    translations: dict[str, str] = field(default_factory=dict)
    id: int | None = None
    embedding: np.ndarray | None = field(default=None, repr=False, compare=False)


@dataclass
class Meeting:
    id: int
    title: str
    started_at: str
    ended_at: str | None
    source: str
    minutes: dict | None
    notes: str
    speakers: dict[int, str]
    segments: list[Segment]
    calendar: dict | None = None   # Outlook meeting: subject, start, end, organizer, attendees…

    @property
    def invitees(self) -> list[str]:
        if not self.calendar:
            return []
        names, seen = [], set()
        for n in [self.calendar.get("organizer", "")] + [a["name"] for a in self.calendar.get("attendees", [])
                                                         if not a.get("declined")]:
            if n and n.lower() not in seen:
                seen.add(n.lower())
                names.append(n)
        return names


def _emb_to_blob(e: np.ndarray | None) -> bytes | None:
    return None if e is None else np.asarray(e, dtype=np.float32).tobytes()


def _blob_to_emb(b: bytes | None) -> np.ndarray | None:
    return None if b is None else np.frombuffer(b, dtype=np.float32).copy()


class Store:
    def __init__(self, path: Path | None = None, key: bytes | None = None):
        self.path = path or (app_home() / "meetings.db.enc")
        self.key = key or crypto.get_key()
        self.lock = threading.RLock()
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        if self.path.exists():
            self.db.deserialize(crypto.read_encrypted(self.path, self.key))
        self.db.executescript(SCHEMA)
        self._migrate()
        self._dirty = False
        self._last_save = time.monotonic()

    def _migrate(self) -> None:
        """Add columns introduced after version 0.1 to databases created by older versions."""
        def cols(table):
            return {r[1] for r in self.db.execute(f"PRAGMA table_info({table})")}
        if "embedding" not in cols("segments"):
            self.db.execute("ALTER TABLE segments ADD COLUMN embedding BLOB")
        if "clip" not in cols("speakers"):
            self.db.execute("ALTER TABLE speakers ADD COLUMN clip BLOB")
        if "calendar_json" not in cols("meetings"):
            self.db.execute("ALTER TABLE meetings ADD COLUMN calendar_json TEXT")

    # ------------------------------------------------------------ persistence
    def save(self) -> None:
        with self.lock:
            self.db.commit()
            data = self.db.serialize()
            crypto.write_encrypted(self.path, data, self.key)
            self._dirty = False
            self._last_save = time.monotonic()

    def save_if_due(self, every_s: float = 30.0) -> None:
        if self._dirty and time.monotonic() - self._last_save >= every_s:
            self.save()

    def _touch(self) -> None:
        self._dirty = True

    # ------------------------------------------------------------ meetings
    def create_meeting(self, title: str, source: str, started: datetime | None = None) -> int:
        started = started or datetime.now()
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO meetings(title, started_at, source) VALUES (?,?,?)",
                (title, started.isoformat(timespec="seconds"), source),
            )
            self._touch()
            return cur.lastrowid

    def end_meeting(self, meeting_id: int) -> None:
        with self.lock:
            self.db.execute("UPDATE meetings SET ended_at=? WHERE id=?",
                            (datetime.now().isoformat(timespec="seconds"), meeting_id))
            self._touch()
        self.save()

    def rename_meeting(self, meeting_id: int, title: str) -> None:
        with self.lock:
            self.db.execute("UPDATE meetings SET title=? WHERE id=?", (title, meeting_id))
            self._touch()

    def set_minutes(self, meeting_id: int, minutes: dict) -> None:
        with self.lock:
            self.db.execute("UPDATE meetings SET minutes_json=? WHERE id=?",
                            (json.dumps(minutes, ensure_ascii=False), meeting_id))
            self._index_minutes(meeting_id, minutes)
            self._touch()
        self.save()

    def set_calendar(self, meeting_id: int, calendar: dict | None) -> None:
        """Link a meeting to its Outlook calendar entry (title, time, organizer, invitees)."""
        with self.lock:
            self.db.execute("UPDATE meetings SET calendar_json=? WHERE id=?",
                            (json.dumps(calendar, ensure_ascii=False) if calendar else None, meeting_id))
            if calendar:
                self.db.execute("DELETE FROM search WHERE meeting_id=? AND segment_id=-1", (meeting_id,))
                people = " ".join([calendar.get("organizer", "")] + [a["name"] for a in calendar.get("attendees", [])])
                self.db.execute("INSERT INTO search(body, meeting_id, segment_id) VALUES (?,?,-1)",
                                (f"{calendar.get('subject', '')} {people}", meeting_id))
            self._touch()

    def set_notes(self, meeting_id: int, notes: str) -> None:
        with self.lock:
            self.db.execute("UPDATE meetings SET notes=? WHERE id=?", (notes, meeting_id))
            self._touch()

    def delete_meeting(self, meeting_id: int) -> None:
        with self.lock:
            for t in ("segments", "speakers"):
                self.db.execute(f"DELETE FROM {t} WHERE meeting_id=?", (meeting_id,))
            self.db.execute("DELETE FROM search WHERE meeting_id=?", (meeting_id,))
            self.db.execute("DELETE FROM meetings WHERE id=?", (meeting_id,))
            self._touch()
        self.save()

    def list_meetings(self) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                """SELECT m.id, m.title, m.started_at, m.ended_at,
                          (SELECT COUNT(*) FROM segments s WHERE s.meeting_id=m.id),
                          (SELECT COUNT(DISTINCT speaker_key) FROM segments s WHERE s.meeting_id=m.id),
                          m.minutes_json IS NOT NULL
                   FROM meetings m ORDER BY m.started_at DESC"""
            ).fetchall()
        return [dict(id=r[0], title=r[1], started_at=r[2], ended_at=r[3], segments=r[4],
                     speakers=r[5], has_minutes=bool(r[6])) for r in rows]

    def get_meeting(self, meeting_id: int) -> Meeting | None:
        with self.lock:
            r = self.db.execute(
                "SELECT id,title,started_at,ended_at,source,minutes_json,notes,calendar_json FROM meetings WHERE id=?",
                (meeting_id,)).fetchone()
            if not r:
                return None
            speakers = dict(self.db.execute(
                "SELECT speaker_key, name FROM speakers WHERE meeting_id=?", (meeting_id,)).fetchall())
            segs = [Segment(idx=s[1], start=s[2], end=s[3], speaker_key=s[4], lang=s[5], text=s[6],
                            translations=json.loads(s[7] or "{}"), id=s[0])
                    for s in self.db.execute(
                        "SELECT id,idx,start,end,speaker_key,lang,text,translations FROM segments "
                        "WHERE meeting_id=? ORDER BY idx", (meeting_id,))]
        return Meeting(id=r[0], title=r[1], started_at=r[2], ended_at=r[3], source=r[4] or "",
                       minutes=json.loads(r[5]) if r[5] else None, notes=r[6] or "",
                       speakers=speakers, segments=segs, calendar=json.loads(r[7]) if r[7] else None)

    # ------------------------------------------------------------ segments
    def add_segment(self, meeting_id: int, seg: Segment) -> int:
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO segments(meeting_id, idx, start, end, speaker_key, lang, text, translations, embedding)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (meeting_id, seg.idx, seg.start, seg.end, seg.speaker_key, seg.lang, seg.text,
                 json.dumps(seg.translations, ensure_ascii=False), _emb_to_blob(seg.embedding)))
            seg.id = cur.lastrowid
            body = "\n".join([seg.text, *seg.translations.values()])
            self.db.execute("INSERT INTO search(body, meeting_id, segment_id) VALUES (?,?,?)",
                            (body, meeting_id, seg.id))
            self._touch()
        self.save_if_due()
        return seg.id

    def _index_minutes(self, meeting_id: int, minutes: dict) -> None:
        self.db.execute("DELETE FROM search WHERE meeting_id=? AND segment_id IS NULL", (meeting_id,))
        self.db.execute("INSERT INTO search(body, meeting_id, segment_id) VALUES (?,?,NULL)",
                        (json.dumps(minutes, ensure_ascii=False), meeting_id))

    # ------------------------------------------------------------ speakers
    def set_speaker(self, meeting_id: int, key: int, name: str, embedding: np.ndarray | None = None,
                    clip: np.ndarray | None = None) -> None:
        with self.lock:
            existing = self.db.execute("SELECT embedding, clip FROM speakers WHERE meeting_id=? AND speaker_key=?",
                                       (meeting_id, key)).fetchone()
            blob = _emb_to_blob(embedding) if embedding is not None else (existing[0] if existing else None)
            clip_blob = (np.asarray(clip, np.int16).tobytes() if clip is not None
                         else (existing[1] if existing else None))
            self.db.execute(
                "INSERT OR REPLACE INTO speakers(meeting_id, speaker_key, name, embedding, clip) VALUES (?,?,?,?,?)",
                (meeting_id, key, name, blob, clip_blob))
            self._touch()

    def speaker_embedding(self, meeting_id: int, key: int) -> np.ndarray | None:
        with self.lock:
            r = self.db.execute("SELECT embedding FROM speakers WHERE meeting_id=? AND speaker_key=?",
                                (meeting_id, key)).fetchone()
        return _blob_to_emb(r[0]) if r else None

    def speaker_clip(self, meeting_id: int, key: int) -> np.ndarray | None:
        """A few seconds of this speaker's voice (16 kHz int16), for "Play voice"."""
        with self.lock:
            r = self.db.execute("SELECT clip FROM speakers WHERE meeting_id=? AND speaker_key=?",
                                (meeting_id, key)).fetchone()
        return np.frombuffer(r[0], dtype=np.int16).copy() if r and r[0] else None

    def regroup_speakers(self, meeting_id: int, n_speakers: int = 0, threshold: float = 0.30) -> int:
        """Re-assign every line of a meeting to speakers using the whole meeting at once.
        Keeps names you gave and voice clips. Returns the number of speakers."""
        from .speakers import _norm, name_groups, regroup

        with self.lock:
            rows = self.db.execute("SELECT id, speaker_key, start, end, embedding FROM segments "
                                   "WHERE meeting_id=? ORDER BY idx", (meeting_id,)).fetchall()
            if not rows:
                return 0
            old = {r[0]: (r[1], r[2], r[3]) for r in self.db.execute(
                "SELECT speaker_key, name, clip, embedding FROM speakers WHERE meeting_id=?", (meeting_id,))}
            embs = [_blob_to_emb(r[4]) for r in rows]
            durs = [max(0.0, r[3] - r[2]) for r in rows]
            old_keys = [r[1] for r in rows]
            if all(e is None for e in embs):  # meeting recorded by version 0.1: nothing to regroup
                return len(set(old_keys))
            labels = regroup(embs, durs, n_speakers, threshold)
            names = name_groups(labels, old_keys, {k: v[0] for k, v in old.items()}, durs)
            for (seg_id, *_), lab in zip(rows, labels):
                self.db.execute("UPDATE segments SET speaker_key=? WHERE id=?", (lab + 1, seg_id))
            self.db.execute("DELETE FROM speakers WHERE meeting_id=?", (meeting_id,))
            for lab in sorted(set(labels)):
                members = [i for i, l in enumerate(labels) if l == lab]
                good = [i for i in members if embs[i] is not None]
                cent = _norm(sum(embs[i] * min(durs[i], 10.0) for i in good)) if good else None
                votes: dict[int, float] = {}
                for i in members:
                    votes[old_keys[i]] = votes.get(old_keys[i], 0.0) + durs[i]
                clip = next((old[k][1] for k in sorted(votes, key=votes.get, reverse=True)
                             if k in old and old[k][1]), None)
                self.db.execute("INSERT INTO speakers(meeting_id, speaker_key, name, embedding, clip) "
                                "VALUES (?,?,?,?,?)", (meeting_id, lab + 1, names[lab], _emb_to_blob(cent), clip))
            self._touch()
        self.save()
        return len(set(labels))

    def merge_speakers(self, meeting_id: int, from_key: int, into_key: int) -> None:
        with self.lock:
            self.db.execute("UPDATE segments SET speaker_key=? WHERE meeting_id=? AND speaker_key=?",
                            (into_key, meeting_id, from_key))
            self.db.execute("UPDATE speakers SET clip=(SELECT clip FROM speakers WHERE meeting_id=? AND speaker_key=?)"
                            " WHERE meeting_id=? AND speaker_key=? AND clip IS NULL",
                            (meeting_id, from_key, meeting_id, into_key))
            self.db.execute("DELETE FROM speakers WHERE meeting_id=? AND speaker_key=?", (meeting_id, from_key))
            self._touch()

    # ------------------------------------------------------------ known voices
    def known_voices(self) -> dict[str, np.ndarray]:
        with self.lock:
            return {n: _blob_to_emb(e) for n, e in self.db.execute("SELECT name, embedding FROM voices")}

    def remember_voice(self, name: str, embedding: np.ndarray) -> None:
        """Add or refine a voiceprint (running average of normalised embeddings)."""
        e = np.asarray(embedding, dtype=np.float32)
        e = e / (np.linalg.norm(e) + 1e-9)
        with self.lock:
            r = self.db.execute("SELECT embedding, samples FROM voices WHERE name=?", (name,)).fetchone()
            if r:
                old, n = _blob_to_emb(r[0]), r[1]
                new = (old * n + e) / (n + 1)
                new /= np.linalg.norm(new) + 1e-9
                self.db.execute("UPDATE voices SET embedding=?, samples=? WHERE name=?",
                                (_emb_to_blob(new), n + 1, name))
            else:
                self.db.execute("INSERT INTO voices(name, embedding) VALUES (?,?)", (name, _emb_to_blob(e)))
            self._touch()
        self.save()

    def forget_voice(self, name: str) -> None:
        with self.lock:
            self.db.execute("DELETE FROM voices WHERE name=?", (name,))
            self._touch()
        self.save()

    # ------------------------------------------------------------ search
    def search(self, query: str, limit: int = 200) -> list[dict]:
        """Returns hits: meeting id/title/date, matching text and segment id (None = minutes)."""
        query = query.strip()
        if not query:
            return []
        terms = [t.replace('"', "") for t in query.split() if t.replace('"', "")]
        fts = " ".join(f'"{t}"*' for t in terms)
        with self.lock:
            try:
                rows = self.db.execute(
                    """SELECT s.meeting_id, m.title, m.started_at, s.segment_id,
                              snippet(search, 0, '[', ']', ' … ', 16)
                       FROM search s JOIN meetings m ON m.id = s.meeting_id
                       WHERE search MATCH ? ORDER BY m.started_at DESC, rank LIMIT ?""",
                    (fts, limit)).fetchall()
            except sqlite3.OperationalError:
                like = f"%{query}%"
                rows = self.db.execute(
                    """SELECT s.meeting_id, m.title, m.started_at, s.segment_id, substr(s.body, 1, 160)
                       FROM search s JOIN meetings m ON m.id = s.meeting_id
                       WHERE s.body LIKE ? ORDER BY m.started_at DESC LIMIT ?""", (like, limit)).fetchall()
            # meeting titles too
            title_rows = self.db.execute(
                "SELECT id, title, started_at FROM meetings WHERE title LIKE ?", (f"%{query}%",)).fetchall()
        hits = [dict(meeting_id=r[0], title=r[1], started_at=r[2], segment_id=r[3], snippet=r[4]) for r in rows]
        seen = {h["meeting_id"] for h in hits}
        hits += [dict(meeting_id=r[0], title=r[1], started_at=r[2], segment_id=None, snippet="(title)")
                 for r in title_rows if r[0] not in seen]
        return hits
