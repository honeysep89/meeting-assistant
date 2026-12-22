import json
import sqlite3

import numpy as np

from meeting_assistant import crypto
from meeting_assistant.config import Settings
from meeting_assistant.speakers import SpeakerTracker, name_groups, regroup
from meeting_assistant.storage import Segment, Store

rng = np.random.default_rng(0)
VOICES = [v / np.linalg.norm(v) for v in rng.normal(size=(4, 192))]


def noisy(v, noise=1.1):
    e = v + rng.normal(size=v.shape) * noise / np.sqrt(len(v))
    return (e / np.linalg.norm(e)).astype(np.float32)


def fake_meeting(n=80, speakers=(0, 1, 2), tiny=None):
    true, embs, durs = [], [], []
    for _ in range(n):
        s = int(rng.choice(speakers))
        d = float(rng.uniform(0.6, 8))
        true.append(s)
        embs.append(noisy(VOICES[s]) if d >= 1.0 else None)
        durs.append(d)
    if tiny is not None:  # one odd short line, e.g. a cough or a bad connection
        true.append(tiny)
        embs.append(noisy(VOICES[3], 0.3))
        durs.append(2.0)
    return true, embs, durs


def purity(true, lab):
    from collections import Counter
    return sum(Counter(t for t, l in zip(true, lab) if l == c).most_common(1)[0][1] for c in set(lab)) / len(lab)


def test_regroup_finds_speakers_automatically():
    true, embs, durs = fake_meeting()
    lab = regroup(embs, durs)
    assert len(set(lab)) == 3 and purity(true, lab) > 0.95
    assert lab[0] == 0  # numbered in order of appearance


def test_tiny_speaker_folded_in_auto_mode_but_kept_when_count_given():
    true, embs, durs = fake_meeting(tiny=3)
    assert len(set(regroup(embs, durs))) == 3
    assert len(set(regroup(embs, durs, n_speakers=4))) == 4


def test_expected_count_merges_down():
    true, embs, durs = fake_meeting(speakers=(0, 1, 2))
    assert len(set(regroup(embs, durs, n_speakers=2))) == 2
    assert regroup([], []) == []
    assert regroup([None, None], [0.5, 0.7]) == [0, 0]


def test_name_groups_keeps_user_names():
    labels = [0, 0, 1, 1, 2]
    old = [5, 5, 7, 8, 9]
    names = name_groups(labels, old, {5: "Ahmed", 7: "Speaker 7", 8: "Sara", 9: "Speaker 9"}, [3, 3, 1, 5, 2])
    assert names == {0: "Ahmed", 1: "Sara", 2: "Speaker 1"}


def test_live_tracker_respects_expected_count():
    s = Settings(expected_speakers=2)
    tr = SpeakerTracker(s, extractor=object())
    seq = [noisy(VOICES[i % 4], 0.2) for i in range(12)]
    it = iter(seq)
    tr.embed = lambda a: next(it)
    for _ in seq:
        tr.assign(np.zeros(3 * 16000, np.float32))
    assert tr.count == 2 and all(c.clip is not None for c in tr.clusters.values())


def test_live_tracker_short_line_cannot_start_new_speaker():
    tr = SpeakerTracker(Settings(), extractor=object())
    it = iter([noisy(VOICES[0], 0.2), noisy(VOICES[1], 0.2), noisy(VOICES[1], 0.2)])
    tr.embed = lambda a: next(it)
    tr.assign(np.zeros(3 * 16000, np.float32))
    tr.assign(np.zeros(int(1.5 * 16000), np.float32))   # different voice but only 1.5 s
    assert tr.count == 1
    tr.assign(np.zeros(3 * 16000, np.float32))           # clear and long: new speaker
    assert tr.count == 2


def test_store_regroup_keeps_names_and_clips():
    st = Store()
    mid = st.create_meeting("m", "mic")
    true, embs, durs = fake_meeting(n=40)
    t = 0.0
    for i, (s, e, d) in enumerate(zip(true, embs, durs)):
        live_key = i % 7 + 1  # a messy live guess: 7 "speakers"
        st.add_segment(mid, Segment(i, t, t + d, live_key, "en", f"line {i}", {}, embedding=e))
        t += d + 0.5
    for k in range(1, 8):
        st.set_speaker(mid, k, f"Speaker {k}", None, np.full(100, k, np.int16))
    st.set_speaker(mid, 1, "Ahmed")
    n = st.regroup_speakers(mid)
    m = st.get_meeting(mid)
    assert n == 3 and len(m.speakers) == 3
    assert "Ahmed" in m.speakers.values()
    assert all(st.speaker_clip(mid, k) is not None for k in m.speakers)
    st.merge_speakers(mid, 2, 1)
    assert set(st.get_meeting(mid).speakers) == {1, 3}


def test_old_database_is_upgraded(app_home):
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE meetings (id INTEGER PRIMARY KEY, title TEXT NOT NULL, started_at TEXT NOT NULL,
            ended_at TEXT, source TEXT, minutes_json TEXT, notes TEXT DEFAULT '');
        CREATE TABLE speakers (meeting_id INTEGER NOT NULL, speaker_key INTEGER NOT NULL, name TEXT NOT NULL,
            embedding BLOB, PRIMARY KEY (meeting_id, speaker_key));
        CREATE TABLE segments (id INTEGER PRIMARY KEY, meeting_id INTEGER NOT NULL, idx INTEGER NOT NULL,
            start REAL NOT NULL, end REAL NOT NULL, speaker_key INTEGER, lang TEXT, text TEXT NOT NULL,
            translations TEXT DEFAULT '{}');
        INSERT INTO meetings VALUES (1, 'old', '2026-12-20T10:00:00', NULL, 'mic', NULL, '');
        INSERT INTO segments VALUES (1, 1, 0, 0, 2, 1, 'ar', 'مرحبا', '{}');
        INSERT INTO speakers VALUES (1, 1, 'Speaker 1', NULL);
    """)
    db.commit()
    app_home.mkdir(parents=True, exist_ok=True)
    key = crypto.get_key()
    crypto.write_encrypted(app_home / "meetings.db.enc", db.serialize(), key)
    st = Store()
    assert st.get_meeting(1).segments[0].text == "مرحبا"
    assert st.regroup_speakers(1) == 1  # nothing to regroup without fingerprints, but no crash


def test_settings_migration(app_home):
    app_home.mkdir(parents=True, exist_ok=True)
    (app_home / "settings.json").write_text(json.dumps({"speaker_threshold": 0.55, "llm_model": "qwen3:14b"}))
    s = Settings.load()
    assert s.speaker_threshold == 0.35 and s.llm_model == "qwen3:14b" and s.settings_version == 2
    s.speaker_threshold = 0.5
    s.save()
    assert Settings.load().speaker_threshold == 0.5  # user's own choice is kept afterwards


def test_second_person_is_found_in_a_very_short_recording():
    embs = [noisy(VOICES[0] + 0.3 * VOICES[1], 0.3), noisy(VOICES[1], 0.3), noisy(VOICES[0], 0.3)]
    assert regroup(embs, [8, 7, 5]) == [0, 1, 0]
