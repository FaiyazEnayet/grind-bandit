"""The explanation and review label must describe the actual pick.

Three false statements were reachable in normal use:

- ``next`` printed "this pick is a review" whenever any candidate
  was a due review, even when the Thompson pick itself was new
  practice, and the logged record carried the same wrong
  ``review_mode``. With one problem solved 8 days ago and the other
  217 untouched, seed 0 picks problem 2 (new practice) and the old
  code still labeled it a review.
- The explanation's recency line reported the most recently
  practiced topic, while the context-v2 recency feature tracks the
  stalest topic. A problem whose array topic was practiced today
  and whose dp topic was never practiced explained itself as both
  "practiced today" and "this topic is getting stale".
- The driver line credited a feature even when every feature
  contribution in the sampled draw was negative, so the named
  factor had pushed the score down, not up.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

from grindbandit import bandit, cli, problems, state as st

DAY = 86400.0
BASE = 1_700_000_000.0


@pytest.fixture
def iso_state(tmp_path, monkeypatch):
    p = tmp_path / "state.json"
    monkeypatch.setenv("GRIND_BANDIT_STATE", str(p))
    return p


def _one_due_review_state():
    return {
        "topics": {},
        "problems": {
            "1": {"attempts": 1, "solved": 1, "last_ts": BASE,
                  "ever_solved": True}
        },
        "log": [],
        "bandit": {},
        "recommendations": [],
        "delayed_quizzes": [],
    }


def test_record_review_mode_describes_the_selected_pick():
    bank = problems.load()
    state = _one_due_review_state()
    now = BASE + 8 * DAY
    cands, has_due_review = cli.select_candidates(bank, state, now)
    assert has_due_review is True
    assert len(cands) == 218
    policy = {"eligibility": cli.assess_eligibility(bank, state, now)}
    record = bandit.build_recommendation(
        state, cands, now, seed=0, review_mode=has_due_review,
        policy=policy)
    selected = next(c for c in record["candidates"] if c["selected"])
    assert record["selected_problem_id"] == 2
    assert selected["eligibility_class"] == "new_practice"
    assert record["review_mode"] is False


def test_next_does_not_call_a_new_pick_a_review(iso_state, capsys,
                                                monkeypatch):
    st.save(_one_due_review_state())
    monkeypatch.setattr(cli, "_now", lambda: BASE + 8 * DAY)
    cli.main(["next", "--seed", "0"])
    out = capsys.readouterr().out
    assert out.startswith("#2 ")
    assert "this pick is a review" not in out
    record = st.load()["recommendations"][-1]
    assert record["selected_problem_id"] == 2
    assert record["review_mode"] is False


def test_common_recommend_review_flag_describes_the_pick():
    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import common

    state = _one_due_review_state()
    problem, _lines, is_review = common.recommend(
        state, seed=0, now=BASE + 8 * DAY)
    assert problem["id"] == 2
    assert is_review is False


def _topic(last_ts):
    return {"alpha": 3.0, "beta": 1.0, "attempts": 1, "solved": 1,
            "last_ts": last_ts}


def test_explanation_names_never_practiced_topics():
    now = BASE + 20 * DAY
    state = {"topics": {"array": _topic(now)}, "problems": {},
             "log": [], "bandit": {}}
    problem = {"id": 999, "title": "Mixed", "difficulty": "Easy",
               "topics": ["array", "dp"]}
    # The recency feature is at its cap because dp was never practiced.
    assert bandit.context(problem, state, now)[3] == 1.0
    expl = bandit.explain_sampled(
        problem, state, now, np.array([0.0, 0.0, 0.0, 2.0, 0.0]))
    assert expl["driver"] == "recency"
    assert "never practiced: dp" in expl["lines"]
    assert "practiced today" not in expl["lines"]


def test_explanation_recency_reports_the_stalest_topic():
    now = BASE + 20 * DAY
    state = {"topics": {"array": _topic(BASE),
                        "dp": _topic(BASE + 18 * DAY)},
             "problems": {}, "log": [], "bandit": {}}
    problem = {"id": 999, "title": "Mixed", "difficulty": "Easy",
               "topics": ["array", "dp"]}
    assert bandit.context(problem, state, now)[3] == pytest.approx(20 / 30)
    expl = bandit.explain_sampled(
        problem, state, now, np.array([0.0, 0.0, 0.0, 2.0, 0.0]))
    assert "stalest topic last touched 20 days ago" in expl["lines"]
    assert "last touched 2 days ago" not in expl["lines"]


def test_explanation_does_not_credit_a_negative_driver():
    now = BASE + 20 * DAY
    state = {"topics": {"array": _topic(now)}, "problems": {},
             "log": [], "bandit": {}}
    problem = {"id": 999, "title": "Mixed", "difficulty": "Easy",
               "topics": ["array", "dp"]}
    theta = np.array([-2.0, -2.0, -2.0, -0.1, 5.0])
    expl = bandit.explain_sampled(problem, state, now, theta)
    assert expl["driver"] == "recency"
    assert expl["driver_contribution"] == pytest.approx(-0.1)
    assert expl["intercept"] == pytest.approx(5.0)
    assert not any("getting stale" in line for line in expl["lines"])
    assert any("no context feature pushed this score up" in line
               for line in expl["lines"])
