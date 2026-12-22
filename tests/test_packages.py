from meeting_assistant import packages


def test_finds_absent_and_outdated_packages(tmp_path):
    r = tmp_path / "requirements.txt"
    r.write_text("# comment\nnumpy>=1.0\nnumpy>=999  # too old\nno-such-package-xyz>=1\n"
                 "other-missing-xyz; sys_platform == 'nowhere'\n")
    assert packages.missing(r) == ["numpy", "no-such-package-xyz"]


def test_this_installation_is_complete():
    assert packages.missing() == []
