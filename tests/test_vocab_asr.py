from meeting_assistant.asr import clean_text
from meeting_assistant.vocab import DEFAULT_CORRECTIONS, apply_corrections, hotwords_string, load_vocabulary, save_user_vocabulary


def test_corrections_whole_words():
    t = apply_corrections("لازم نحدث الفايروول والسيرفرات ونسوي باك اب بالسيرفر", DEFAULT_CORRECTIONS)
    assert t == "لازم نحدث Firewall و Servers ونسوي backup بـ Server"
    assert apply_corrections("نركب فايروول جديد", DEFAULT_CORRECTIONS) == "نركب Firewall جديد"
    # not inside other words
    assert apply_corrections("سيرفرنا", DEFAULT_CORRECTIONS) == "سيرفرنا"


def test_user_vocabulary_roundtrip():
    save_user_vocabulary(["FortiGate 600E"], {"فورتي جيت": "FortiGate"})
    terms, corr = load_vocabulary()
    assert "FortiGate 600E" in terms and corr["فورتي جيت"] == "FortiGate"
    assert "VLAN" in hotwords_string(terms)


def test_clean_text_drops_hallucinations_and_loops():
    assert clean_text("اشترك في القناة") == ""
    assert clean_text("Thanks for watching!") == ""
    assert clean_text("...") == ""
    assert clean_text("ok so ok so ok so ok so we start") .count("ok so") == 1
    assert clean_text("  نبدأ   الاجتماع ") == "نبدأ الاجتماع"
