import numpy as np

from meeting_assistant import crypto
from meeting_assistant.storage import Segment, Store


def _fill(store):
    mid = store.create_meeting("Network upgrade", "both")
    store.add_segment(mid, Segment(0, 0.0, 4.0, 1, "ar", "لازم نرقي الفايروول قبل نهاية الشهر",
                                   {"en": "We must upgrade the firewall before the end of the month",
                                    "ur": "ہمیں مہینے کے آخر سے پہلے فائر وال کو اپ گریڈ کرنا ہوگا"}))
    store.add_segment(mid, Segment(1, 5.0, 8.0, 2, "en", "I will configure the VLANs on Sunday",
                                   {"ar": "سأقوم بتكوين شبكات VLAN يوم الأحد"}))
    store.set_speaker(mid, 1, "Ahmed", np.ones(4, np.float32))
    store.set_speaker(mid, 2, "Speaker 2")
    store.end_meeting(mid)
    return mid


def test_encrypted_roundtrip(app_home):
    s = Store()
    mid = _fill(s)
    raw = (app_home / "meetings.db.enc").read_bytes()
    assert raw.startswith(crypto.MAGIC)
    assert b"VLAN" not in raw and "الفايروول".encode() not in raw and b"SQLite format" not in raw
    s2 = Store()
    m = s2.get_meeting(mid)
    assert m.title == "Network upgrade" and len(m.segments) == 2
    assert m.speakers == {1: "Ahmed", 2: "Speaker 2"}
    assert m.segments[0].translations["en"].startswith("We must")
    assert np.allclose(s2.speaker_embedding(mid, 1), 1)


def test_wrong_key_cannot_read(app_home):
    s = Store()
    _fill(s)
    try:
        Store(key=b"\0" * 32)
    except Exception:
        return
    raise AssertionError("opened with the wrong key")


def test_search_arabic_english_urdu():
    s = Store()
    mid = _fill(s)
    assert {h["meeting_id"] for h in s.search("firewall")} == {mid}
    assert s.search("الفايروول")[0]["meeting_id"] == mid
    assert s.search("vlan")  # case-insensitive, prefix
    assert s.search("فائر")   # Urdu prefix
    assert s.search("upgrade")[0]["title"] == "Network upgrade"
    assert s.search("zzzz") == []
    assert s.search('bad"query(') is not None


def test_minutes_indexed_and_merge_delete():
    s = Store()
    mid = _fill(s)
    s.set_minutes(mid, {"summary": "Approved Palo Alto purchase", "action_items": []})
    assert any(h["segment_id"] is None for h in s.search("Palo"))
    s.merge_speakers(mid, 2, 1)
    assert {x.speaker_key for x in s.get_meeting(mid).segments} == {1}
    s.delete_meeting(mid)
    assert s.get_meeting(mid) is None and s.search("firewall") == []


def test_known_voices_average():
    s = Store()
    s.remember_voice("Ahmed", np.array([1, 0, 0], np.float32))
    s.remember_voice("Ahmed", np.array([0, 1, 0], np.float32))
    v = Store().known_voices()["Ahmed"]
    assert np.allclose(v, np.array([1, 1, 0]) / np.sqrt(2), atol=1e-5)
    s.forget_voice("Ahmed")
    assert "Ahmed" not in s.known_voices()
