"""Export must never overwrite the live state file.

`export --out <state file>` used to truncate the state file and write
the export over it: a CSV export replaced the JSON state outright, so
every later command failed to load it, and a JSON export rewrote the
live state outside the locked, atomic save path. The destination is
now refused before anything is written, however the path is spelled.
"""

import json
import os

import pytest

from grindbandit import cli, state as st


@pytest.fixture
def iso_state(tmp_path, monkeypatch):
    p = tmp_path / "state.json"
    monkeypatch.setenv("GRIND_BANDIT_STATE", str(p))
    return p


@pytest.mark.parametrize("fmt", ["csv", "json"])
def test_export_onto_state_file_is_refused(iso_state, capsys, fmt):
    cli.main(["log", "1", "solved", "--minutes", "20"])
    before = iso_state.read_bytes()
    with pytest.raises(SystemExit) as exc:
        cli.main(["export", "--format", fmt, "--out", str(iso_state)])
    assert exc.value.code == 1
    assert "state file" in capsys.readouterr().err
    assert iso_state.read_bytes() == before
    assert len(st.load()["log"]) == 1


def test_export_onto_state_file_via_alias_is_refused(iso_state, tmp_path):
    cli.main(["log", "1", "solved", "--minutes", "20"])
    before = iso_state.read_bytes()
    dotted = tmp_path / "." / "state.json"
    link = tmp_path / "link.json"
    os.symlink(iso_state, link)
    for alias in (dotted, link):
        with pytest.raises(SystemExit):
            cli.main(["export", "--format", "csv", "--out", str(alias)])
        assert iso_state.read_bytes() == before
    assert len(st.load()["log"]) == 1


def test_export_onto_future_state_path_is_refused(iso_state):
    # No state file exists yet. A CSV written to that path would sit
    # where the state belongs and break every later load, so the
    # refusal cannot depend on the file already existing.
    assert not iso_state.exists()
    with pytest.raises(SystemExit):
        cli.main(["export", "--format", "csv", "--out", str(iso_state)])
    assert not iso_state.exists()


def test_export_to_a_different_file_still_works(iso_state, tmp_path):
    cli.main(["log", "1", "solved", "--minutes", "20"])
    out = tmp_path / "history.json"
    cli.main(["export", "--format", "json", "--out", str(out)])
    assert len(json.load(open(out))["log"]) == 1
    assert len(st.load()["log"]) == 1
