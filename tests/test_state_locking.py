"""The state lock must cover the whole read-modify-write sequence.

Saves were serialized, but commands loaded with no lock held and only
locked for the write itself. Two commands interleaved as load, load,
save, save therefore both wrote successfully, and the second save
silently overwrote the first command's update even though the lock
serialized the writes. These tests pin that a command holds the lock
from its load through its save, so a competing command gets an
explicit StateConflictError it can retry instead of a lost update.
"""

import pytest

from grindbandit import cli, problems, state as st


@pytest.fixture
def iso_state(tmp_path, monkeypatch):
    p = tmp_path / "state.json"
    monkeypatch.setenv("GRIND_BANDIT_STATE", str(p))
    return p


def _blank_state():
    return {"schema_version": 1, "topics": {}, "problems": {}, "log": [],
            "bandit": {}, "recommendations": [], "delayed_quizzes": []}


def test_interleaved_log_commands_do_not_lose_an_update(iso_state, monkeypatch):
    # Deterministic interleave, no timing races: the outer log command
    # loads the state, then (via the problem-bank load that follows)
    # a second log command runs to completion before the outer one
    # modifies and saves. On the old code the second command succeeds
    # and the outer save then overwrites its attempt. With the lock
    # held across the outer read-modify-write, the second command
    # conflicts explicitly and succeeds on retry, so both attempts
    # are retained.
    monkeypatch.setattr(st, "LOCK_TIMEOUT_SECONDS", 0.2)
    real_load = problems.load
    nested = {"attempted": False, "conflict": False}

    def load_with_interleave():
        bank = real_load()
        if not nested["attempted"]:
            nested["attempted"] = True
            try:
                cli.main(["log", "322", "failed", "--minutes", "10"])
            except st.StateConflictError:
                nested["conflict"] = True
        return bank

    monkeypatch.setattr(cli.problems, "load", load_with_interleave)
    cli.main(["log", "1", "solved", "--minutes", "20"])
    if nested["conflict"]:
        # The conflict message directs a reload and retry; do that now
        # that the first command has finished and released the lock.
        cli.main(["log", "322", "failed", "--minutes", "10"])

    assert nested["conflict"], (
        "second log command ran inside the first command's "
        "read-modify-write instead of conflicting with its lock"
    )
    ids = sorted(e["problem_id"] for e in st.load()["log"])
    assert ids == [1, 322]


def test_locked_state_holds_lock_across_load_and_save(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "LOCK_TIMEOUT_SECONDS", 0.2)
    path = str(tmp_path / "state.json")
    st.save(_blank_state(), path)

    with st.locked_state(path) as (state, save):
        state["log"].append({"problem_id": 1})
        # Another writer cannot save while the transaction is open.
        with pytest.raises(st.StateConflictError):
            st.save(_blank_state(), path)
        # Saving from inside the transaction does not deadlock
        # against the lock it already holds.
        save()

    assert st.load(path)["log"] == [{"problem_id": 1}]
    # The lock is released when the transaction ends.
    st.save(_blank_state(), path)
    assert st.load(path)["log"] == []


def test_locked_state_releases_lock_without_saving_on_error(tmp_path):
    path = str(tmp_path / "state.json")
    st.save(_blank_state(), path)

    with pytest.raises(RuntimeError, match="boom"):
        with st.locked_state(path) as (state, save):
            state["log"].append({"problem_id": 1})
            raise RuntimeError("boom")

    # Nothing was written, and the lock does not stay held.
    assert st.load(path)["log"] == []
    st.save(_blank_state(), path)
