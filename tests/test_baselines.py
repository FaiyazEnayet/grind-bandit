"""Stage 3 GB18: simpler-policy challenger and policy complexity gate.

A contextual bandit is not automatically preferable to a well-tuned
noncontextual or spaced scheduler. The predeclared baselines are
seeded uniform eligible choice, least-recently-practiced,
lowest-mastery, fixed spaced repetition, and noncontextual Thompson
sampling, compared against the present LinTS on identical eligible
sets, attempt budget, topic coverage, novelty, and simulation seeds.

The comparison ranks with confidence intervals over independent
simulated learner trajectories, never a single seed, and reports
paired delayed retention and solve outcomes. The complexity gate
retains the simpler policy when the advanced advantage is not
supported. Simulation validates the machinery only: a simulation
win is never evidence about real users and never promotes a policy,
and no causal lift is estimated from historical nonrandom
self-selection.
"""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import pytest

from grindbandit import bandit, mastery
from grindbandit.cli import select_candidates
from grindbandit.policies import registry as reg
from grindbandit.research import baselines
from grindbandit.research import compare_policies as cp
from grindbandit.research import policy_comparison as pc

DAY = 86400.0
NOW = 1_750_000_000.0


def _problem(pid, difficulty, topics):
    return {"id": pid, "title": f"P{pid}", "difficulty": difficulty,
            "topics": list(topics)}


def _state(topics=None, problems=None, log=None):
    return {"topics": topics or {}, "problems": problems or {},
            "log": log or [], "bandit": {}}


def _topic_entry(alpha, beta, last_ts):
    return {"alpha": alpha, "beta": beta, "last_ts": last_ts,
            "attempts": 0, "solved": 0}


def _log_entry(pid, topics, solved, ts):
    return {"problem_id": pid, "topics": list(topics), "solved": solved,
            "ts": ts}


def _cands():
    return [_problem(1, "Easy", ["array"]),
            _problem(2, "Easy", ["dp"]),
            _problem(3, "Easy", ["graph"])]


def test_stage3_grind_bandit_18_baseline_names_predeclared():
    """The comparison covers exactly the five predeclared baselines
    plus the present LinTS, and LinTS is still the only production
    policy under the unchanged policy-v1 registry."""
    assert baselines.BASELINE_NAMES == [
        "uniform", "least_recent", "lowest_mastery",
        "spaced_repetition", "noncontextual_ts"]
    assert cp.COMPARED_POLICIES == ["lints"] + baselines.BASELINE_NAMES
    assert reg.POLICY_VERSION == "policy-v1"
    assert reg.active_production_policy() == "lints"


def test_stage3_grind_bandit_18_uniform_is_seeded_and_covers():
    """Uniform eligible choice is seeded: the same seed always picks
    the same problem, and across seeds every eligible problem gets
    picked, so the seed rather than a hidden ordering decides."""
    cands = _cands()
    state = _state()
    first = baselines.pick("uniform", cands, state, NOW, 30.0, seed=7)
    assert baselines.pick("uniform", cands, state, NOW, 30.0,
                          seed=7)["id"] == first["id"]
    seen = {baselines.pick("uniform", cands, state, NOW, 30.0, seed=s)["id"]
            for s in range(100)}
    assert seen == {1, 2, 3}
    assert baselines.pick("uniform", [], state, NOW, 30.0, seed=7) is None


def test_stage3_grind_bandit_18_least_recent_picks_stalest_topic():
    """Least-recently-practiced picks the candidate whose weakest
    topic went longest without practice. A never-practiced topic
    counts as the full 30-day cap, so it wins over any practiced
    topic; ties go to the lowest id."""
    state = _state(topics={
        "array": _topic_entry(1, 1, NOW - 20 * DAY),
        "dp": _topic_entry(1, 1, NOW - 2 * DAY),
        "graph": _topic_entry(1, 1, None)})
    assert baselines.pick("least_recent", _cands(), state, NOW, 30.0,
                          seed=7)["id"] == 3
    state = _state(topics={
        "array": _topic_entry(1, 1, NOW - 20 * DAY),
        "dp": _topic_entry(1, 1, NOW - 2 * DAY),
        "graph": _topic_entry(1, 1, NOW - 5 * DAY)})
    assert baselines.pick("least_recent", _cands(), state, NOW, 30.0,
                          seed=7)["id"] == 1


def test_stage3_grind_bandit_18_lowest_mastery_picks_biggest_gap():
    """Lowest-mastery picks the problem whose weakest topic has the
    lowest modeled mastery, ties to the lowest id. This is the same
    rule the GB17 weakest-topic challenger uses, restated here as
    the predeclared simplest baseline."""
    state = _state(topics={
        "array": _topic_entry(9, 1, NOW),
        "dp": _topic_entry(1, 4, NOW),
        "graph": _topic_entry(1, 1, NOW)})
    assert baselines.pick("lowest_mastery", _cands(), state, NOW, 30.0,
                          seed=7)["id"] == 2
    state = _state(topics={
        "array": _topic_entry(1, 1, NOW),
        "dp": _topic_entry(1, 1, NOW),
        "graph": _topic_entry(9, 1, NOW)})
    assert baselines.pick("lowest_mastery", _cands(), state, NOW, 30.0,
                          seed=7)["id"] == 1


def test_stage3_grind_bandit_18_spaced_repetition_prefers_due_review():
    """Fixed spaced repetition puts a due review ahead of new
    practice. Problem 1 has two consecutive solves, so it sits on
    the 7-day rung and is 3 days overdue after 10 days; problem 2
    has one solve, so it sits on the 3-day rung and is not due
    after 2 days. The most overdue review wins."""
    state = _state(
        topics={"dp": _topic_entry(5, 5, NOW - 10 * DAY),
                "array": _topic_entry(1, 1, None)},
        problems={
            "1": {"ever_solved": True, "last_ts": NOW - 10 * DAY,
                  "attempts": 2, "solved": 2},
            "2": {"ever_solved": True, "last_ts": NOW - 2 * DAY,
                  "attempts": 1, "solved": 1}},
        log=[_log_entry(1, ["dp"], True, NOW - 11 * DAY),
             _log_entry(1, ["dp"], True, NOW - 10 * DAY),
             _log_entry(2, ["dp"], True, NOW - 2 * DAY)])
    cands = [_problem(3, "Easy", ["array"]),
             _problem(1, "Medium", ["dp"]),
             _problem(2, "Medium", ["dp"])]
    assert baselines.pick("spaced_repetition", cands, state, NOW, 30.0,
                          seed=7)["id"] == 1


def test_stage3_grind_bandit_18_spaced_repetition_falls_back_when_none_due():
    """When no review is due, fixed spaced repetition falls back to
    least-recently-practiced: the never-practiced array problem wins
    over the not-yet-due dp review. A never-attempted problem is new
    practice, never a review, even with no history at all."""
    state = _state(
        topics={"dp": _topic_entry(5, 5, NOW - 1 * DAY),
                "array": _topic_entry(1, 1, None)},
        problems={"1": {"ever_solved": True, "last_ts": NOW - 1 * DAY,
                        "attempts": 2, "solved": 2}},
        log=[_log_entry(1, ["dp"], True, NOW - 2 * DAY),
             _log_entry(1, ["dp"], True, NOW - 1 * DAY)])
    cands = [_problem(2, "Easy", ["array"]),
             _problem(1, "Medium", ["dp"])]
    assert baselines.pick("spaced_repetition", cands, state, NOW, 30.0,
                          seed=7)["id"] == 2
    assert baselines.pick("spaced_repetition", _cands(), _state(), NOW,
                          30.0, seed=7)["id"] == 1


def test_stage3_grind_bandit_18_spaced_ladder_uses_consecutive_solves():
    """The ladder rung counts consecutive solves only: a failure
    resets the streak, so a problem solved, failed, then solved
    sits on the 1-day rung, not the 3-day rung, and is due after
    2 days while the two-clean-solve problem is not."""
    log = [_log_entry(1, ["dp"], True, NOW - 9 * DAY),
           _log_entry(1, ["dp"], False, NOW - 8 * DAY),
           _log_entry(1, ["dp"], True, NOW - 2 * DAY),
           _log_entry(2, ["dp"], True, NOW - 3 * DAY),
           _log_entry(2, ["dp"], True, NOW - 2 * DAY)]
    assert baselines.consecutive_solves(1, log) == 1
    assert baselines.consecutive_solves(2, log) == 2
    state = _state(
        topics={"dp": _topic_entry(5, 5, NOW - 2 * DAY)},
        problems={
            "1": {"ever_solved": True, "last_ts": NOW - 2 * DAY,
                  "attempts": 3, "solved": 2},
            "2": {"ever_solved": True, "last_ts": NOW - 2 * DAY,
                  "attempts": 2, "solved": 2}},
        log=log)
    cands = [_problem(2, "Medium", ["dp"]), _problem(1, "Medium", ["dp"])]
    assert baselines.pick("spaced_repetition", cands, state, NOW, 30.0,
                          seed=7)["id"] == 1


def test_stage3_grind_bandit_18_noncontextual_ts_uses_only_outcomes():
    """Noncontextual Thompson sampling keeps one Beta per topic from
    logged solve outcomes only, with no context features. It is
    deterministic for a fixed seed, and with 10 solves on array
    against 10 failures on dp it picks the array problem on nearly
    every seed."""
    log = ([_log_entry(1, ["array"], True, NOW - (10 - i) * DAY)
            for i in range(10)]
           + [_log_entry(2, ["dp"], False, NOW - (10 - i) * DAY)
              for i in range(10)])
    state = _state(log=log)
    cands = [_problem(1, "Easy", ["array"]),
             _problem(2, "Easy", ["dp"])]
    assert baselines.pick("noncontextual_ts", cands, state, NOW, 30.0,
                          seed=7)["id"] == baselines.pick(
                              "noncontextual_ts", cands, state, NOW, 30.0,
                              seed=7)["id"]
    wins = sum(1 for s in range(200)
               if baselines.pick("noncontextual_ts", cands, state, NOW,
                                 30.0, seed=s)["id"] == 1)
    assert wins >= 195, wins
    assert baselines.pick("noncontextual_ts", [], state, NOW, 30.0,
                          seed=7) is None


def test_stage3_grind_bandit_18_unknown_baseline_rejected():
    """An unknown baseline name is rejected instead of silently
    falling back to a default pick."""
    with pytest.raises(ValueError):
        baselines.pick("not_a_baseline", _cands(), _state(), NOW, 30.0,
                       seed=7)


def test_stage3_grind_bandit_18_picks_do_not_mutate_state():
    """Baselines only read: picking changes no log entry and no
    modeled mastery, so a shadow comparison cannot move live state."""
    state = _state(
        topics={"array": _topic_entry(4, 2, NOW),
                "dp": _topic_entry(2, 4, NOW - 5 * DAY),
                "graph": _topic_entry(3, 3, NOW - 2 * DAY)},
        log=[_log_entry(1, ["array"], True, NOW - 3 * DAY),
             _log_entry(2, ["dp"], False, NOW - 2 * DAY)])
    before = copy.deepcopy(state)
    for name in baselines.BASELINE_NAMES:
        baselines.pick(name, _cands(), state, NOW, 30.0, seed=7)
    assert state["log"] == before["log"]
    assert state["topics"] == before["topics"]


def test_stage3_grind_bandit_18_policies_are_eligibility_matched():
    """Every policy in the comparison draws from the same eligible
    set in one simulated world: the candidate ids are identical
    for all six policies, every first pick stays inside that set,
    and every session is scored on the same quiz set, so the
    observations, eligible choices, and budget are shared."""
    bank, state, learner, now = pc.build_world(seed=7)
    cands, _ = select_candidates(bank, state, now)
    ids = {p["id"] for p in cands}
    assert ids, "the built world must have eligible candidates"
    quiz = pc.quiz_set(bank, state)
    for name in cp.COMPARED_POLICIES:
        fresh_ids = {p["id"] for p in
                     select_candidates(bank, copy.deepcopy(state), now)[0]}
        assert fresh_ids == ids, name
        picked = cp.dispatch(name, cands, state, now, 30.0, seed=7)
        assert picked is None or picked["id"] in ids, name
        report = pc.run_session(name, bank, state, learner, now, 30.0,
                                seed=7, quiz=quiz, pick_fn=cp.dispatch)
        assert report["policy"] == name
        assert report["budget_minutes"] == 30.0
        # The quiz set handed to every session is the same list; the
        # scored subset can only shrink, when a policy practiced a
        # quiz problem and it stops being a transfer test for it.
        assert report["n_quiz"] <= len(quiz), name
        assert report["n_quiz"] > 0, name
        assert 0 <= report["n_solved"] <= report["n_picks"]
        assert report["solve_rate"] == pytest.approx(
            report["n_solved"] / report["n_picks"]
            if report["n_picks"] else 0.0)


def test_stage3_grind_bandit_18_compare_covers_all_policies_and_budgets():
    """The comparison runs every policy at the stated budget and
    reports paired delayed retention and solve outcomes with a
    confidence interval per policy, plus the complexity verdict.
    The real-data note states plainly that no causal lift is
    estimated from historical logs."""
    report = cp.compare(budgets=(15,), replications=4, base_seed=7)
    assert report["policies"] == cp.COMPARED_POLICIES
    assert report["replications"] == 4
    assert report["budgets"] == [15]
    cells = {(r["policy"], r["budget"]) for r in report["rows"]}
    for name in cp.COMPARED_POLICIES:
        assert (name, 15) in cells, name
    for row in report["rows"]:
        assert 0.0 <= row["transfer_proxy_mean"] <= 1.0
        assert 0.0 <= row["solve_rate_mean"] <= 1.0
        assert row["transfer_diff_ci_low"] <= row["transfer_diff_ci_high"]
        assert row["n_replications"] == 4
    assert report["complexity_verdict"] in ("RETAIN_SIMPLER",
                                            "LINTS_SUPPORTED")
    assert "causal" in report["real_data_note"].lower()
    assert "no causal" in report["real_data_note"].lower()


def test_stage3_grind_bandit_18_complexity_gate_on_fabricated_rows():
    """The gate itself, checked on fabricated rows. When the best
    simpler policy's interval includes zero, LinTS has no supported
    advantage and the simpler policy is retained. When the interval
    for the simpler policy sits entirely below zero at a majority
    of budgets, LinTS has a supported advantage. A simpler policy
    whose interval sits entirely above zero is flagged as the
    simulation challenger."""
    rows = []
    for budget in (15, 30, 60):
        rows.append({"policy": "lints", "budget": budget,
                     "transfer_diff_vs_lints_mean": 0.0,
                     "transfer_diff_ci_low": 0.0,
                     "transfer_diff_ci_high": 0.0,
                     "overrun_flag": False, "starvation_flag": False})
        rows.append({"policy": "lowest_mastery", "budget": budget,
                     "transfer_diff_vs_lints_mean": 0.001,
                     "transfer_diff_ci_low": -0.005,
                     "transfer_diff_ci_high": 0.007,
                     "overrun_flag": False, "starvation_flag": False})
    verdict = cp.complexity_verdict(rows, budgets=(15, 30, 60))
    assert verdict["verdict"] == "RETAIN_SIMPLER"
    assert verdict["best_simpler"] == "lowest_mastery"
    assert verdict["simpler_challenger"] is None
    supported = []
    for budget in (15, 30, 60):
        supported.append({"policy": "lints", "budget": budget,
                          "transfer_diff_vs_lints_mean": 0.0,
                          "transfer_diff_ci_low": 0.0,
                          "transfer_diff_ci_high": 0.0,
                          "overrun_flag": False,
                          "starvation_flag": False})
        low, high = (-0.05, -0.01) if budget != 60 else (-0.005, 0.007)
        supported.append({"policy": "lowest_mastery", "budget": budget,
                          "transfer_diff_vs_lints_mean": -0.03,
                          "transfer_diff_ci_low": low,
                          "transfer_diff_ci_high": high,
                          "overrun_flag": False,
                          "starvation_flag": False})
    verdict = cp.complexity_verdict(supported, budgets=(15, 30, 60))
    assert verdict["verdict"] == "LINTS_SUPPORTED"
    challenger = []
    for budget in (15,):
        challenger.append({"policy": "lints", "budget": budget,
                           "transfer_diff_vs_lints_mean": 0.0,
                           "transfer_diff_ci_low": 0.0,
                           "transfer_diff_ci_high": 0.0,
                           "overrun_flag": False,
                           "starvation_flag": False})
        challenger.append({"policy": "uniform", "budget": budget,
                           "transfer_diff_vs_lints_mean": 0.02,
                           "transfer_diff_ci_low": 0.01,
                           "transfer_diff_ci_high": 0.03,
                           "overrun_flag": False,
                           "starvation_flag": False})
    verdict = cp.complexity_verdict(challenger, budgets=(15,))
    assert verdict["simpler_challenger"] == "uniform"


def test_stage3_grind_bandit_18_real_data_verdict_not_identifiable():
    """The scripted demo history holds 30 attempts and no delayed
    quizzes at all, so the real-data verdict is NOT IDENTIFIABLE
    with zero linked observations, and the report never offers a
    causal lift from that history."""
    from common import build_demo_state

    state = build_demo_state(42)
    verdict = cp.real_data_verdict(state)
    assert verdict["verdict"] == "NOT_IDENTIFIABLE", verdict
    assert verdict["n_linked_observations"] == 0
    assert verdict["n_attempts"] == 30
    assert "causal" in verdict["note"].lower()


def test_stage3_grind_bandit_18_production_untouched():
    """The comparison never rewrites live state: the feature version
    stays context-v2, the decay stays 30 days, LinTS stays the only
    production policy, and the GB17 policy list is unchanged."""
    from common import build_demo_state

    state = build_demo_state(42)
    before = {t: mastery.mean(state, t) for t in state["topics"]}
    cp.real_data_verdict(state)
    after = {t: mastery.mean(state, t) for t in state["topics"]}
    assert before == after
    assert bandit.FEATURE_VERSION == "context-v2"
    assert mastery.HALF_LIFE_DAYS == 30.0
    assert reg.active_production_policy() == "lints"
    assert reg.POLICY_NAMES == ["lints", "shortest_duration",
                                "weakest_topic", "due_first",
                                "cost_aware_lints", "constrained_lints"]
