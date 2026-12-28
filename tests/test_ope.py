"""Stage 3 GB19: honest OPE feasibility/identifiability gate.

Logged estimated propensities alone do not validate inverse propensity
scoring. The diagnostics in ``grindbandit.research.ope_diagnostics``
run first and refuse to estimate whenever the log cannot support the
target policy: unlinked exposure, missing support, uncheckable
propensity Monte Carlo error, extreme importance weights, a collapsed
effective sample size, time leakage, or missing outcomes. Only when
every diagnostic passes does ``grindbandit.research.ope_estimators``
return IPS, self-normalized IPS, and doubly robust values, each with
a standard error and a prespecified Monte Carlo uncertainty bound.

The gate is validated on synthetic logged data with a known ground
truth, never on real practice data: the scripted demo history holds
30 attempts and no delayed quizzes, so nothing real is identifiable
here. Simulation validates the machinery only.
"""

import math
import random
import statistics

import pytest

from grindbandit.research import ope_diagnostics as od
from grindbandit.research import ope_estimators as oe

# True mean reward per action in the synthetic world, fixed before
# any estimate is looked at. Action C is the best action; the target
# policies below shift mass toward it.
TRUE_MEANS = {"A": 0.2, "B": 0.5, "C": 0.8}

# Prespecified Monte Carlo uncertainty bound: an estimate matches the
# known expected reward when it lands within this many estimator
# standard errors of the truth, plus a small allowance for the
# add-one smoothing shift in the logged propensities.
Z_BOUND = 3.0
SMOOTHING_ALLOWANCE = 0.005

NOW = 1_750_000_000.0


def _simulate(logging_probs, target_probs, n=20000, seed=7,
              samples=10000):
    """Logged rows from a known logging policy and target policy.

    Each row draws an action from ``logging_probs``, a Bernoulli
    reward with the action's true mean, and a logged propensity equal
    to the true logging probability (the add-one smoothed Monte Carlo
    estimate behind it is summarized by its sample count, exactly as
    GB3 records carry ``samples`` on the recommendation record).
    The target policy value is the exact sum over actions.
    """
    rng = random.Random(seed)
    actions = sorted(logging_probs)
    truth = sum(target_probs[a] * TRUE_MEANS[a] for a in actions)
    rows = []
    for i in range(n):
        draw = rng.random()
        cumulative = 0.0
        action = actions[-1]
        for a in actions:
            cumulative += logging_probs[a]
            if draw < cumulative:
                action = a
                break
        reward = 1.0 if rng.random() < TRUE_MEANS[action] else 0.0
        rows.append({
            "attempt_id": f"att-{i}",
            "recommendation_id": f"rec-{i}",
            "action": action,
            "logging_probability": logging_probs[action],
            "logging_probability_samples": samples,
            "target_probability": target_probs[action],
            "reward": reward,
            "exposure_ts": NOW + i,
            "outcome_ts": NOW + i + 3600.0,
        })
    recommendations = {
        f"rec-{i}": {
            "selected_problem_id": rows[i]["action"],
            "candidates": [
                {"problem_id": a,
                 "estimated_selection_probability": logging_probs[a]}
                for a in actions
            ],
        }
        for i in range(n)
    }
    return rows, recommendations, truth


def _check_matches_truth(result, truth):
    assert result["estimable"] is True, result["reasons"]
    for name in ("ips", "snips", "doubly_robust"):
        est = result[name]
        assert est["value"] is not None
        bound = Z_BOUND * est["standard_error"] + SMOOTHING_ALLOWANCE
        assert abs(est["value"] - truth) <= bound, (
            f"{name} {est['value']:.4f} misses truth {truth:.4f} "
            f"by more than {bound:.4f}")


def test_stage3_grind_bandit_19_uniform_logging_shifted_target():
    rows, recs, truth = _simulate(
        {"A": 0.5, "B": 0.3, "C": 0.2},
        {"A": 0.2, "B": 0.3, "C": 0.5}, seed=7)
    result = oe.estimate(rows, target_actions={"A", "B", "C"},
                         target_probabilities={"A": 0.2, "B": 0.3,
                                               "C": 0.5},
                         recommendations=recs)
    _check_matches_truth(result, truth)


def test_stage3_grind_bandit_19_epsilon_greedy_logging_near_deterministic_target():
    rows, recs, truth = _simulate(
        {"A": 0.8, "B": 0.1, "C": 0.1},
        {"A": 0.9, "B": 0.05, "C": 0.05}, seed=11)
    result = oe.estimate(rows, target_actions={"A", "B", "C"},
                         target_probabilities={"A": 0.9, "B": 0.05,
                                               "C": 0.05},
                         recommendations=recs)
    _check_matches_truth(result, truth)


def test_stage3_grind_bandit_19_on_policy_weights_are_one():
    rows, recs, truth = _simulate(
        {"A": 0.25, "B": 0.35, "C": 0.4},
        {"A": 0.25, "B": 0.35, "C": 0.4}, seed=13)
    result = oe.estimate(rows, target_actions={"A", "B", "C"},
                         target_probabilities={"A": 0.25, "B": 0.35,
                                               "C": 0.4},
                         recommendations=recs)
    _check_matches_truth(result, truth)
    diag = result["diagnostics"]
    assert diag["importance_weights"]["max"] == 1.0
    assert diag["effective_sample_size_fraction"] == 1.0


def test_stage3_grind_bandit_19_zero_support_target_action_not_identifiable():
    # The target policy puts 0.3 on C, but the logging policy never
    # serves C: no row carries it and its logging probability is 0.
    rows, recs, _ = _simulate(
        {"A": 0.6, "B": 0.4},
        {"A": 0.5, "B": 0.5}, seed=7)
    result = oe.estimate(rows, target_actions={"A", "B", "C"},
                         target_probabilities={"A": 0.35, "B": 0.35,
                                               "C": 0.3},
                         recommendations=recs)
    assert result["estimable"] is False
    assert result["ips"] is None
    assert result["snips"] is None
    assert result["doubly_robust"] is None
    assert any("support" in r for r in result["reasons"])


def test_stage3_grind_bandit_19_missing_action_zero_logging_probability():
    # A row was taken under an action whose logged propensity is 0:
    # the action was never actually served under the stated logging
    # policy, so the weight is undefined and nothing is estimated.
    rows, recs, _ = _simulate(
        {"A": 0.5, "B": 0.3, "C": 0.2},
        {"A": 0.2, "B": 0.3, "C": 0.5}, n=500, seed=7)
    rows[0] = dict(rows[0], logging_probability=0.0)
    result = oe.estimate(rows, target_actions={"A", "B", "C"},
                         target_probabilities={"A": 0.2, "B": 0.3,
                                               "C": 0.5},
                         recommendations=recs)
    assert result["estimable"] is False
    assert result["ips"] is None
    assert any("propensity" in r for r in result["reasons"])


def test_stage3_grind_bandit_19_low_support_collapses_effective_sample_size():
    # The target policy is nearly deterministic on C, which the
    # logging policy serves with probability 0.01: weights explode
    # and the effective sample size collapses below the gate.
    rows, recs, _ = _simulate(
        {"A": 0.495, "B": 0.495, "C": 0.01},
        {"A": 0.01, "B": 0.01, "C": 0.98}, n=5000, seed=7)
    result = oe.estimate(rows, target_actions={"A", "B", "C"},
                         target_probabilities={"A": 0.01, "B": 0.01,
                                               "C": 0.98},
                         recommendations=recs)
    assert result["estimable"] is False
    assert result["ips"] is None
    diag = result["diagnostics"]
    assert diag["effective_sample_size_fraction"] < od.MIN_ESS_FRACTION
    assert any("effective sample size" in r for r in result["reasons"])


def test_stage3_grind_bandit_19_unlinked_outcome_not_estimable():
    rows, recs, _ = _simulate(
        {"A": 0.5, "B": 0.3, "C": 0.2},
        {"A": 0.2, "B": 0.3, "C": 0.5}, n=500, seed=7)
    rows[3] = dict(rows[3], recommendation_id=None, reward=None)
    result = oe.estimate(rows, target_actions={"A", "B", "C"},
                         target_probabilities={"A": 0.2, "B": 0.3,
                                               "C": 0.5},
                         recommendations=recs)
    assert result["estimable"] is False
    assert result["ips"] is None
    assert any("linkage" in r or "outcome" in r
               for r in result["reasons"])


def test_stage3_grind_bandit_19_unknown_recommendation_breaks_linkage():
    rows, recs, _ = _simulate(
        {"A": 0.5, "B": 0.3, "C": 0.2},
        {"A": 0.2, "B": 0.3, "C": 0.5}, n=500, seed=7)
    rows[5] = dict(rows[5], recommendation_id="rec-does-not-exist")
    result = oe.estimate(rows, target_actions={"A", "B", "C"},
                         target_probabilities={"A": 0.2, "B": 0.3,
                                               "C": 0.5},
                         recommendations=recs)
    assert result["estimable"] is False
    assert any("linkage" in r for r in result["reasons"])


def test_stage3_grind_bandit_19_logged_action_must_match_recommendation():
    rows, recs, _ = _simulate(
        {"A": 0.5, "B": 0.3, "C": 0.2},
        {"A": 0.2, "B": 0.3, "C": 0.5}, n=500, seed=7)
    recs = dict(recs)
    recs["rec-5"] = dict(recs["rec-5"], selected_problem_id="B")
    result = oe.estimate(rows, target_actions={"A", "B", "C"},
                         target_probabilities={"A": 0.2, "B": 0.3,
                                               "C": 0.5},
                         recommendations=recs)
    assert result["estimable"] is False
    assert any("linkage" in r for r in result["reasons"])


def test_stage3_grind_bandit_19_propensity_mc_error_must_be_bounded():
    # A logged propensity of 0.01 from only 100 Monte Carlo samples
    # has a worst-case standard error of 0.05, five times the
    # propensity itself: the estimate behind the log is not known
    # accurately enough to trust the weight.
    rows, recs, _ = _simulate(
        {"A": 0.5, "B": 0.3, "C": 0.2},
        {"A": 0.2, "B": 0.3, "C": 0.5}, n=500, seed=7)
    rows[0] = dict(rows[0], logging_probability=0.01,
                   logging_probability_samples=100)
    result = oe.estimate(rows, target_actions={"A", "B", "C"},
                         target_probabilities={"A": 0.2, "B": 0.3,
                                               "C": 0.5},
                         recommendations=recs)
    assert result["estimable"] is False
    assert any("Monte Carlo" in r for r in result["reasons"])


def test_stage3_grind_bandit_19_outcome_before_exposure_is_leakage():
    rows, recs, _ = _simulate(
        {"A": 0.5, "B": 0.3, "C": 0.2},
        {"A": 0.2, "B": 0.3, "C": 0.5}, n=500, seed=7)
    rows[0] = dict(rows[0], outcome_ts=NOW - 100.0)
    result = oe.estimate(rows, target_actions={"A", "B", "C"},
                         target_probabilities={"A": 0.2, "B": 0.3,
                                               "C": 0.5},
                         recommendations=recs)
    assert result["estimable"] is False
    assert any("leakage" in r for r in result["reasons"])


def test_stage3_grind_bandit_19_diagnostics_report_weight_percentiles():
    rows, recs, _ = _simulate(
        {"A": 0.5, "B": 0.3, "C": 0.2},
        {"A": 0.2, "B": 0.3, "C": 0.5}, n=2000, seed=7)
    diag = od.diagnose(rows, target_actions={"A", "B", "C"},
                       recommendations=recs)
    assert diag["estimable"] is True
    weights = diag["importance_weights"]
    assert 0.4 <= weights["p50"] <= 1.0
    assert weights["p99"] == 2.5
    assert weights["max"] == 2.5
    assert weights["fraction_above_cap"] == 0.0
    assert diag["support"]["fraction"] == 1.0
    assert diag["linkage"]["fraction"] == 1.0
    assert diag["unique_assessment_coverage"]["fraction"] == 1.0
    assert diag["time_leakage"]["count"] == 0
    assert diag["missing_outcomes"] == 0


def test_stage3_grind_bandit_19_no_default_lift_number():
    # The gate returns no numeric policy value at all when the
    # diagnostics fail: callers cannot mistake a refusal for a lift.
    rows, recs, _ = _simulate(
        {"A": 0.6, "B": 0.4},
        {"A": 0.5, "B": 0.5}, n=100, seed=7)
    result = oe.estimate(rows, target_actions={"A", "B", "C"},
                         target_probabilities={"A": 0.35, "B": 0.35,
                                               "C": 0.3},
                         recommendations=recs)
    assert result["estimable"] is False
    assert result["ips"] is None and result["snips"] is None
    assert result["doubly_robust"] is None
    assert result["sensitivity"] is None
    assert result["reasons"]


# --- Cross-fitted doubly robust, direct method, intervals, clipping ---
#
# The in-sample per-action model used before collapsed exactly to
# the direct method whenever the propensity was constant within an
# action (the correction sums to zero action by action), while
# reporting the correction terms' standard error. The tests below
# pin the cross-fitted estimator, the direct-method baseline, the
# 95 percent intervals, the declared propensity clip, and the
# strict validation that replaced silent coercion.

TARGET = {"A": 0.2, "B": 0.3, "C": 0.5}
LOGGING = {"A": 0.5, "B": 0.3, "C": 0.2}


def test_doubly_robust_recovers_truth_inside_ci_and_beats_ips_se():
    rows, recs, truth = _simulate(LOGGING, TARGET, n=20000, seed=7)
    result = oe.estimate(rows, target_probabilities=TARGET,
                         recommendations=recs)
    assert result["estimable"] is True, result["reasons"]
    assert truth == pytest.approx(0.59)
    for name in ("ips", "snips", "direct_method", "doubly_robust"):
        est = result[name]
        low, high = est["ci95"]
        assert low <= truth <= high, (name, est)
        assert high - low == pytest.approx(
            2 * oe.CI_Z * est["standard_error"])
        assert est["confidence_level"] == 0.95
        assert est["n_rows"] == 20000
    dr = result["doubly_robust"]
    # Exact measured values on this deterministic fixture.
    assert dr["value"] == pytest.approx(0.594578, abs=1e-6)
    assert dr["standard_error"] == pytest.approx(0.003771, abs=1e-6)
    assert result["direct_method"]["value"] == pytest.approx(
        0.594589, abs=1e-6)
    # Cross-fitting: DR no longer collapses to the direct method.
    assert dr["value"] != result["direct_method"]["value"]
    assert dr["correction_value"] != 0.0
    assert dr["folds"] == 5
    assert dr["fold_assignment"] == "attempt_id_hash"
    assert dr["direct_model_fallbacks"] == 0
    # DR standard error is well under the IPS standard error.
    assert dr["standard_error"] < 0.65 * result["ips"]["standard_error"]
    # Clipping is declared everywhere it applies, and did not bind.
    assert result["propensity_clip"] == oe.DEFAULT_PROPENSITY_CLIP
    for name in ("ips", "snips", "doubly_robust"):
        assert result[name]["propensity_clip"] == 0.01
        assert result[name]["clipped_rows"] == 0
    assert result["direct_method"]["propensity_clip"] is None


def test_doubly_robust_variance_and_coverage_over_seeded_reps():
    # Deterministic seeds, known ground truth 0.59: over 100 logged
    # datasets of 1500 rows the cross-fitted DR estimator's
    # empirical variance is a fraction of the IPS variance and its
    # 95 percent interval covers at close to the nominal rate.
    truth = sum(TARGET[a] * TRUE_MEANS[a] for a in TARGET)
    ips_values = []
    dr_values = []
    dr_covered = 0
    reps = 100
    for seed in range(reps):
        rng = random.Random(1000 + seed)
        rows = []
        for i in range(1500):
            draw = rng.random()
            action = "A" if draw < 0.5 else ("B" if draw < 0.8 else "C")
            rows.append({
                "attempt_id": f"s{seed}-{i}",
                "action": action,
                "logging_probability": LOGGING[action],
                "target_probability": TARGET[action],
                "reward": 1.0 if rng.random() < TRUE_MEANS[action]
                else 0.0,
            })
        ips_est = oe.ips(rows, TARGET)
        dr_est = oe.doubly_robust(rows, TARGET)
        ips_values.append(ips_est["value"])
        dr_values.append(dr_est["value"])
        low, high = dr_est["ci95"]
        dr_covered += low <= truth <= high
    assert statistics.mean(dr_values) == pytest.approx(truth, abs=0.01)
    assert statistics.mean(ips_values) == pytest.approx(truth, abs=0.01)
    ratio = (statistics.variance(dr_values)
             / statistics.variance(ips_values))
    assert ratio < 0.55, ratio
    assert 0.88 <= dr_covered / reps <= 1.0


def test_doubly_robust_is_deterministic_and_order_invariant():
    rows, _recs, _truth = _simulate(LOGGING, TARGET, n=2000, seed=7)
    first = oe.doubly_robust(rows, TARGET)
    again = oe.doubly_robust(list(rows), TARGET)
    reversed_rows = oe.doubly_robust(list(reversed(rows)), TARGET)
    assert first == again
    # Folds hash the attempt id, so row order cannot move the split.
    assert reversed_rows["value"] == pytest.approx(
        first["value"], abs=1e-9)
    assert reversed_rows["standard_error"] == pytest.approx(
        first["standard_error"], abs=1e-9)


def test_direct_method_exact_answer_and_unavailable_se():
    rows = [
        {"attempt_id": "1", "action": "A",
         "logging_probability": 0.5, "target_probability": 0.25,
         "reward": 1.0},
        {"attempt_id": "2", "action": "A",
         "logging_probability": 0.5, "target_probability": 0.25,
         "reward": 0.0},
        {"attempt_id": "3", "action": "B",
         "logging_probability": 0.5, "target_probability": 0.75,
         "reward": 1.0},
        {"attempt_id": "4", "action": "B",
         "logging_probability": 0.5, "target_probability": 0.75,
         "reward": 1.0},
    ]
    est = oe.direct_method(rows, {"A": 0.25, "B": 0.75})
    assert est["value"] == pytest.approx(0.875)
    assert est["standard_error"] == pytest.approx(0.125)
    assert est["action_counts"] == {"A": 2, "B": 2}
    # One logged row for a target action: no invented variance.
    thin = oe.direct_method(rows[:3], {"A": 0.25, "B": 0.75})
    assert thin["standard_error"] is None
    assert thin["ci95"] is None
    # An unseen target action is refused, never priced as zero.
    unseen = [dict(row, target_probability=0.25) if row["action"] == "A"
              else dict(row, target_probability=0.5) for row in rows]
    with pytest.raises(ValueError, match="no logged rows"):
        oe.direct_method(unseen, {"A": 0.25, "B": 0.5, "C": 0.25})


def test_propensity_clipping_is_declared_and_counted():
    rows = []
    for i in range(100):
        rows.append({"attempt_id": f"a{i}", "action": "A",
                     "logging_probability": 0.001,
                     "target_probability": 0.5, "reward": 1.0})
        rows.append({"attempt_id": f"b{i}", "action": "B",
                     "logging_probability": 0.5,
                     "target_probability": 0.5, "reward": 0.0})
    target = {"A": 0.5, "B": 0.5}
    clipped = oe.ips(rows, target)
    # Weight for A rows is 0.5 / 0.01 = 50 after the declared floor.
    assert clipped["value"] == pytest.approx(25.0)
    assert clipped["propensity_clip"] == 0.01
    assert clipped["clipped_rows"] == 100
    unclipped = oe.ips(rows, target, propensity_clip=None)
    assert unclipped["value"] == pytest.approx(250.0)
    assert unclipped["propensity_clip"] is None
    assert unclipped["clipped_rows"] == 0
    dr = oe.doubly_robust(rows, target)
    assert dr["clipped_rows"] == 100
    for bad_clip in (0.0, -0.1, 1.5, float("nan"), "0.01", True):
        with pytest.raises(ValueError):
            oe.ips(rows, target, propensity_clip=bad_clip)


def test_clipping_never_rescues_a_log_past_the_gate():
    # Unclipped weights of 500 refuse estimation outright, even
    # though the declared floor would tame them: clipping is a
    # variance guard inside the gate, not an identifiability fix.
    rows = []
    recs = {}
    for i in range(100):
        rows.append({
            "attempt_id": f"a{i}", "recommendation_id": f"ra{i}",
            "action": "A", "logging_probability": 0.001,
            "logging_probability_samples": 10000000,
            "target_probability": 0.5, "reward": 1.0,
            "exposure_ts": NOW + i, "outcome_ts": NOW + i + 60.0})
        recs[f"ra{i}"] = {
            "selected_problem_id": "A",
            "candidates": [
                {"problem_id": "A",
                 "estimated_selection_probability": 0.001},
                {"problem_id": "B",
                 "estimated_selection_probability": 0.999}]}
        rows.append({
            "attempt_id": f"b{i}", "recommendation_id": f"rb{i}",
            "action": "B", "logging_probability": 0.5,
            "logging_probability_samples": 10000,
            "target_probability": 0.5, "reward": 0.0,
            "exposure_ts": NOW + i, "outcome_ts": NOW + i + 60.0})
        recs[f"rb{i}"] = {
            "selected_problem_id": "B",
            "candidates": [
                {"problem_id": "A",
                 "estimated_selection_probability": 0.5},
                {"problem_id": "B",
                 "estimated_selection_probability": 0.5}]}
    result = oe.estimate(rows, target_probabilities={"A": 0.5,
                                                      "B": 0.5},
                         recommendations=recs)
    assert result["estimable"] is False
    assert result["doubly_robust"] is None
    assert any("importance weight" in r for r in result["reasons"])


def _one_row(**overrides):
    row = {"attempt_id": "x", "action": "A",
           "logging_probability": 0.5, "target_probability": 0.5,
           "reward": 1.0}
    row.update(overrides)
    return row


def test_direct_estimators_reject_invalid_input_without_coercion():
    target = {"A": 0.5, "B": 0.5}
    good = [_one_row(),
            _one_row(attempt_id="y", action="B", reward=0.0)]
    assert oe.ips(good, target)["value"] == pytest.approx(0.5)
    bad_row_sets = [
        [],
        [_one_row(reward=float("nan"))],
        [_one_row(reward=float("inf"))],
        [_one_row(reward=True)],
        [_one_row(reward="1")],
        [_one_row(reward=None)],
        [_one_row(logging_probability=0.0)],
        [_one_row(logging_probability=-0.1)],
        [_one_row(logging_probability=1.5)],
        [_one_row(logging_probability=float("nan"))],
        [_one_row(logging_probability=True)],
        [_one_row(target_probability=-0.1)],
        [_one_row(target_probability=1.5)],
        # Row probability disagrees with the policy for action A.
        [_one_row(target_probability=0.9)],
        ["not a dict"],
    ]
    for bad in bad_row_sets:
        with pytest.raises(ValueError):
            oe.ips(bad, target)
        with pytest.raises(ValueError):
            oe.doubly_robust(bad, target)
    for bad_target in ({"A": 0.8, "B": 0.6}, {"A": -0.5, "B": 1.5},
                       {"A": float("nan"), "B": 1.0}, {}, None,
                       {"A": 0.0, "B": 0.0}):
        with pytest.raises(ValueError):
            oe.doubly_robust(good, bad_target)
    for bad_folds in (1, 2.5, True, "5"):
        with pytest.raises(ValueError):
            oe.doubly_robust(good, target, folds=bad_folds)
    with pytest.raises(ValueError, match="exceeds"):
        oe.doubly_robust(good, target, folds=3)
    # DR refuses a target action with no logged rows at all.
    with pytest.raises(ValueError, match="positivity"):
        oe.doubly_robust(
            [dict(row, target_probability=0.25)
             if row["action"] == "A"
             else dict(row, target_probability=0.5) for row in good],
            {"A": 0.25, "B": 0.5, "C": 0.25})
    # SNIPS with zero weight everywhere is undefined, not zero.
    zero = [_one_row(target_probability=0.0)]
    with pytest.raises(ValueError, match="undefined"):
        oe.snips(zero)


def test_estimate_refuses_corrupt_logs_with_named_reasons():
    def run(mutate):
        rows, recs, _truth = _simulate(LOGGING, TARGET, n=500, seed=7)
        mutate(rows, recs)
        return oe.estimate(rows, target_probabilities=TARGET,
                           recommendations=recs)

    cases = [
        (lambda r, c: r.__setitem__(
            0, dict(r[0], reward=float("nan"))), "finite"),
        (lambda r, c: r.__setitem__(
            0, dict(r[0], reward=True)), "finite"),
        (lambda r, c: r.__setitem__(
            0, dict(r[0], logging_probability=2.0)), "propensity"),
        (lambda r, c: [r.__setitem__(
            i, dict(x, target_probability=0.9))
            for i, x in enumerate(r)], "disagrees"),
        (lambda r, c: r.extend(dict(x) for x in r[:50]),
         "duplicate"),
        (lambda r, c: r.__setitem__(
            0, dict(r[0], exposure_ts=None)), "exposure"),
        (lambda r, c: [r.__setitem__(
            i, dict(x, logging_probability_se=-1.0))
            for i, x in enumerate(r)], "standard error"),
        (lambda r, c: r.__setitem__(
            0, dict(r[0], logging_probability_samples="10000")),
         "sample count"),
        (lambda r, c: c.__setitem__("rec-0", "oops"), "malformed"),
        # Logged propensity disagrees with the recommendation
        # record's stored candidate probability.
        (lambda r, c: r.__setitem__(
            0, dict(r[0], logging_probability=0.99)),
         "propensity mismatch"),
    ]
    for mutate, fragment in cases:
        result = run(mutate)
        assert result["estimable"] is False, fragment
        assert result["ips"] is None
        assert result["direct_method"] is None
        assert result["doubly_robust"] is None
        assert any(fragment in reason
                   for reason in result["reasons"]), (
            fragment, result["reasons"])
    # A target action set that disagrees with the policy refuses.
    rows, recs, _truth = _simulate(LOGGING, TARGET, n=500, seed=7)
    result = oe.estimate(rows, target_probabilities=TARGET,
                         target_actions={"A"}, recommendations=recs)
    assert result["estimable"] is False
    assert any("target_actions disagrees" in r
               for r in result["reasons"])
    # A malformed policy is a caller error and raises.
    with pytest.raises(ValueError, match="sum to 1"):
        oe.estimate(rows, target_probabilities={"A": 0.8, "B": 0.6,
                                                "C": 0.6},
                    recommendations=recs)


# --- Adversarial audit fixes ---------------------------------------
#
# Single-row certainty, overflow, duplicate ids in the direct
# estimators, order-dependent folds, an MC error record that
# contradicts its sample count, candidate-stripped records, and the
# direct method under contextual logging.


def test_single_row_standard_error_is_unavailable_not_zero():
    row = [_one_row()]
    for est in (oe.ips(row, {"A": 0.5, "B": 0.5}),
                oe.snips(row, {"A": 0.5, "B": 0.5})):
        assert est["value"] == pytest.approx(1.0)
        assert est["standard_error"] is None
        assert est["ci95"] is None
        assert est["mc_bound"] is None


def test_overflow_raises_instead_of_returning_inf_or_nan():
    rows = [{"attempt_id": str(i), "action": "A",
             "logging_probability": 0.01, "target_probability": 1.0,
             "reward": 1e308} for i in range(10)]
    with pytest.raises(ValueError, match="non-finite"):
        oe.ips(rows, {"A": 1.0}, propensity_clip=None)


def test_direct_estimators_refuse_duplicate_attempt_ids():
    rows = [_one_row(), _one_row(action="B", reward=0.0)]
    target = {"A": 0.5, "B": 0.5}
    for estimator in (oe.ips, oe.snips, oe.direct_method,
                      oe.doubly_robust):
        with pytest.raises(ValueError, match="duplicates"):
            estimator(rows, target)


def test_doubly_robust_requires_attempt_ids_for_folds():
    rows = [{"action": "A" if i % 2 else "B",
             "logging_probability": 0.5, "target_probability": 0.5,
             "reward": float(i % 2)} for i in range(20)]
    with pytest.raises(ValueError, match="attempt_id"):
        oe.doubly_robust(rows, {"A": 0.5, "B": 0.5})


def test_fold_fallback_is_order_invariant():
    # Few rows, many folds: hashing leaves a fold empty and the
    # fallback deals by hash rank, a function of the attempt ids
    # alone, so reversing the log cannot move a row between folds.
    rows = [{"attempt_id": f"att-{i}",
             "action": "A" if i % 3 else "B",
             "logging_probability": 0.5, "target_probability": 0.5,
             "reward": float((i * i) % 7) / 7.0}
            for i in range(12)]
    target = {"A": 0.5, "B": 0.5}
    forward = oe.doubly_robust(rows, target, folds=10)
    reversed_rows = oe.doubly_robust(list(reversed(rows)), target,
                                     folds=10)
    assert forward["fold_assignment"] in (
        "attempt_id_hash", "attempt_id_hash_rank")
    assert reversed_rows["value"] == pytest.approx(
        forward["value"], abs=1e-9)
    assert reversed_rows["fold_assignment"] == \
        forward["fold_assignment"]


def test_mc_error_inconsistent_with_sample_count_refuses():
    rows, recs, _truth = _simulate(LOGGING, TARGET, n=500, seed=7)
    for row in rows:
        row["logging_probability_se"] = 0.0
        row["logging_probability_samples"] = 10
    result = oe.estimate(rows, target_probabilities=TARGET,
                         recommendations=recs)
    assert result["estimable"] is False
    assert result["ips"] is None
    assert any("inconsistent" in r for r in result["reasons"])


def test_record_stripped_of_candidates_cannot_link():
    rows, recs, _truth = _simulate(LOGGING, TARGET, n=500, seed=7)
    stripped = {rid: {"selected_problem_id":
                      rec["selected_problem_id"]}
                for rid, rec in recs.items()}
    result = oe.estimate(rows, target_probabilities=TARGET,
                         recommendations=stripped)
    assert result["estimable"] is False
    assert result["ips"] is None
    assert any("malformed" in r for r in result["reasons"])


def test_direct_method_labels_estimand_under_contextual_logging():
    # Context x in {0, 1} equally likely. Logging serves A with
    # probability 0.9 when x = 1 and 0.1 when x = 0; A's reward
    # mean is x itself, B pays 0. The context-free target that
    # always takes A is worth exactly 0.5, but A's observed mean
    # is about 0.9 because A was mostly served where it pays. IPS
    # and doubly robust stay identified; the direct method must
    # label what it actually estimates.
    rng = random.Random(0)
    rows = []
    for i in range(20000):
        x = i % 2
        p_a = 0.9 if x else 0.1
        action = "A" if rng.random() < p_a else "B"
        rows.append({
            "attempt_id": str(i), "action": action,
            "logging_probability": p_a if action == "A" else 1 - p_a,
            "target_probability": 1.0 if action == "A" else 0.0,
            "reward": float(x) if action == "A" else 0.0})
    direct = oe.direct_method(rows, {"A": 1.0})
    assert direct["value"] == pytest.approx(0.8996, abs=1e-3)
    assert direct["estimand"] == \
        "target_weighted_observed_action_means"
    assert direct["max_within_action_propensity_range"] == \
        pytest.approx(0.8)
    assert oe.ips(rows, {"A": 1.0})["value"] == pytest.approx(
        0.5, abs=0.01)
    assert oe.doubly_robust(rows, {"A": 1.0})["value"] == \
        pytest.approx(0.5, abs=0.01)
    # Constant propensity within each action: the direct method
    # does estimate the policy value, and says so.
    plain, _recs, _truth = _simulate(LOGGING, TARGET, n=2000, seed=7)
    assert oe.direct_method(plain, TARGET)["estimand"] == \
        "policy_value"
