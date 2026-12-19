"""Impossible durations are refused instead of recorded or modeled.

A zero or negative attempt length, review window, mastery half-life, or
spaced-review interval has no meaning. Before this guard each one was
accepted silently: negative minutes landed in the attempt log and its
totals, a non-positive review window printed an empty review, a zero
half-life crashed decay, and a negative half-life or review interval
quietly inverted the model (mastery growing with idle time, every
solved problem instantly due).
"""

import math

import pytest

from grindbandit import bandit, cli, mastery, state as st


@pytest.fixture
def iso_state(tmp_path, monkeypatch):
    p = tmp_path / "state.json"
    monkeypatch.setenv("GRIND_BANDIT_STATE", str(p))
    return p


@pytest.mark.parametrize("minutes", ["0", "-5"])
def test_log_refuses_non_positive_minutes(iso_state, minutes):
    with pytest.raises(SystemExit):
        cli.main(["log", "1", "solved", "--minutes", minutes])
    assert st.load()["log"] == []


@pytest.mark.parametrize("weeks", ["0", "-2"])
def test_review_refuses_non_positive_weeks(iso_state, weeks):
    cli.main(["log", "1", "solved", "--minutes", "20"])
    with pytest.raises(SystemExit):
        cli.main(["review", "--weeks", weeks])


@pytest.mark.parametrize("bad", [0, -1.0, math.inf, math.nan, True, "soon"])
def test_half_life_config_must_be_positive_and_finite(bad):
    with pytest.raises(ValueError, match="half_life_days"):
        mastery.half_life_days({"config": {"half_life_days": bad}})


@pytest.mark.parametrize("bad", [0, -7.0, math.inf, math.nan, False, "weekly"])
def test_review_interval_config_must_be_positive_and_finite(bad):
    with pytest.raises(ValueError, match="review_interval_days"):
        bandit.review_interval_days({"config": {"review_interval_days": bad}})


def test_replay_refuses_non_positive_half_life():
    entries = [{"ts": 1000.0, "topics": ["array"], "solved": True}]
    with pytest.raises(ValueError, match="half_life_days"):
        mastery.replay(entries, 1000.0, half_life_days=0)


def test_valid_durations_still_work(iso_state, capsys):
    assert mastery.half_life_days({}) == mastery.HALF_LIFE_DAYS
    assert mastery.half_life_days({"config": {"half_life_days": 14}}) == 14.0
    assert bandit.review_interval_days({}) == bandit.REVIEW_INTERVAL_DAYS
    assert bandit.review_interval_days(
        {"config": {"review_interval_days": 3.5}}) == 3.5
    cli.main(["log", "1", "solved", "--minutes", "1"])
    assert st.load()["log"][0]["minutes"] == 1
    cli.main(["review", "--weeks", "1"])
    assert "Weekly review: last 1 week(s)" in capsys.readouterr().out
