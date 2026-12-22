import numpy as np

from meeting_assistant.config import Settings
from meeting_assistant.minutes import MinutesWriter, mark_mine, my_names, next_days, tasks_by_person
from meeting_assistant.speakers import SpeakerTracker, name_groups, recognise
from meeting_assistant.storage import Segment, Store
from tests.test_minutes import REQUESTS, ollama  # noqa: F401
from tests.test_export import meeting
from tests.test_regroup import VOICES, noisy

NAMES = ["S.Ali", "Ali", "علي"]


def items(*owners):
    return {"action_items": [{"task": f"t{i}", "owner": o, "assigned_by": "Ahmed", "deadline": ""}
                             for i, o in enumerate(owners)]}


def mine(*owners, names=NAMES):
    return [a["mine"] for a in mark_mine(items(*owners), names)["action_items"]]


def test_my_names():
    assert my_names(Settings(my_name="S.Ali", my_other_names="Ali، علي, Ali")) == NAMES
    assert my_names(Settings()) == []


def test_which_tasks_are_mine():
    assert mine("S.Ali", "ali", "علي", "Sara, Ali", "Sara and Ali", "Everyone", "الجميع") == [True] * 7
    assert mine("Ali Hassan", "Sara", "Unassigned", "", "Alia") == [False] * 5
    assert mine("S.Ali", "Everyone", names=[]) == [False, False]
    out = mark_mine(items("علي", "Sara and Ali"), NAMES)["action_items"]
    assert [a["owner"] for a in out] == ["S.Ali", "Sara, S.Ali"]


def test_tasks_by_person_order():
    m = mark_mine(items("Unassigned", "Sara", "Ali", "Sara"), NAMES)
    assert [(n, len(t)) for n, t in tasks_by_person(m)] == [("S.Ali", 1), ("Sara", 2), ("Unassigned", 1)]


def test_prompt_tells_who_the_user_is(ollama):  # noqa: F811
    m = meeting(None)
    m.segments = m.segments[:2]
    out = MinutesWriter(Settings(ollama_url=ollama, my_name="Ahmed", my_other_names="أحمد")).write(m)
    assert "The user of this app is Ahmed, also called أحمد" in REQUESTS[-1]["messages"][1]["content"]
    assert out["me"] == "Ahmed" and out["action_items"][0]["mine"]


def test_renaming_a_speaker_corrects_the_tasks():
    st = Store()
    mid = st.create_meeting("m", "mic")
    for k in (1, 2, 12):
        st.add_segment(mid, Segment(k, k, k + 1, k, "en", "x"))
        st.set_speaker(mid, k, f"Speaker {k}")
    m = items("Speaker 1", "Speaker 12", "Speaker 2") | {"summary": "Speaker 1 asked Speaker 12."}
    st.set_minutes(mid, mark_mine(m, []))
    st.rename_speaker(mid, 1, "Ahmed")
    st.mark_me(mid, 2, "S.Ali")
    got = st.get_meeting(mid)
    assert got.minutes["summary"] == "Ahmed asked Speaker 12."
    assert [(a["owner"], a["mine"]) for a in got.minutes["action_items"]] == [
        ("Ahmed", False), ("Speaker 12", False), ("S.Ali", True)]
    assert got.is_me(2) and not got.is_me(1)
    st.mark_me(mid, 12, "S.Ali")        # two groups were both me
    got = st.get_meeting(mid)
    assert set(got.speakers) == {1, 12} and got.minutes["action_items"][1]["mine"]


# ---------------------------------------------------------------- my voice
def test_my_voice_is_marked_live_even_when_others_come_first():
    me = VOICES[1]
    tr = SpeakerTracker(Settings(), known_voices={"S.Ali": me}, me="S.Ali", extractor=object())
    seq = [0, 1, 2, 1, 0, 1]
    it = iter([noisy(VOICES[i], 0.3) for i in seq])
    tr.embed = lambda a: next(it)
    names = []
    for _ in seq:
        key, _changed = tr.assign(np.zeros(3 * 16000, np.float32))
        names.append(tr.clusters[key].name)
    assert [n == "S.Ali" for n in names] == [i == 1 for i in seq] and tr.count == 3


def test_groups_with_my_voice_become_one():
    embs = [noisy(VOICES[i], 0.2) for i in (0, 1, 2, 2)]
    labels, names = recognise([0, 1, 2, 3], embs, [5.0] * 4, {i: f"Speaker {i + 1}" for i in range(4)},
                              {"S.Ali": VOICES[2], "Sara": VOICES[1]}, "S.Ali")
    assert labels == [0, 1, 2, 2] and names == {0: "Speaker 1", 1: "Sara", 2: "S.Ali"}


def test_a_stray_line_does_not_give_my_name_to_somebody_else():
    labels = [0, 0, 0, 1]
    names = name_groups(labels, [9, 9, 5, 5], {9: "Speaker 9", 5: "S.Ali"}, [20, 20, 2, 6])
    assert names == {0: "Speaker 1", 1: "S.Ali"}


def test_prompt_lists_the_coming_dates():
    days = next_days("2026-12-22T10:00:00")
    assert days.startswith("Wed 2026-12-23") and "Sun 2026-12-27" in days and next_days("") == ""


def test_empty_answer_is_asked_again(monkeypatch):
    answers = [items() | {"summary": "s"}, items("Ahmed") | {"summary": "s"}]
    monkeypatch.setattr(MinutesWriter, "check", lambda self: (True, ""))
    monkeypatch.setattr(MinutesWriter, "_chat", lambda self, user, language: answers.pop(0))
    assert len(MinutesWriter(Settings()).write(meeting(None))["action_items"]) == 1
