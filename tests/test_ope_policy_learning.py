"""Contextual doubly robust policy learning with an honest gate.

The context-free OPE study evaluates one distribution over actions.
This study learns a contextual softmax policy from logged candidate
sets and decides adoption on a held-out split the learner never
saw, with cluster-robust paired inference. The synthetic world is
known exactly: each row has a type in {0, 1, 2}, the matching
action pays with probability 0.8 and the others 0.3, logging is
uniform, so the uniform incumbent is worth exactly 0.4667 and the
oracle 0.8. Simulation validates the machinery only; nothing here
estimates a value from real practice data.
"""

import copy
import random

import pytest

from grindbandit import bandit, problems, state as st
from grindbandit.research import ope_policy_learning as pl

NOW = 1_750_000_000.0


def _simulate(n=4000, seed=7, signal=True, logging=(1 / 3, 1 / 3, 1 / 3),
              clusters=None):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        row_type = rng.randrange(3)
        candidates = [
            {"action": a,
             "context": [1.0 if a == row_type else 0.0, 1.0],
             "logging_probability": logging[a]}
            for a in range(3)
        ]
        draw = rng.random()
        action = 0 if draw < logging[0] else (
            1 if draw < logging[0] + logging[1] else 2)
        mean = (0.8 if action == row_type else 0.3) if signal else 0.5
        row = {
            "attempt_id": f"att-{seed}-{i}",
            "action": action,
            "candidates": candidates,
            "reward": 1.0 if rng.random() < mean else 0.0,
            "context_ts": NOW + i,
            "exposure_ts": NOW + i,
            "outcome_ts": NOW + i + 3600.0,
            "logging_probability_samples": 100000,
            "feature_version": "synthetic-v1",
            "feature_names": ["match", "bias"],
        }
        if clusters is not None:
            row["cluster_id"] = f"learner-{i % clusters}"
        rows.append(row)
    return rows


def _true_value(theta, signal=True):
    values = []
    for row_type in range(3):
        contexts = [[1.0 if a == row_type else 0.0, 1.0]
                    for a in range(3)]
        pi = pl.softmax_policy_probabilities(contexts, theta)
        means = [(0.8 if a == row_type else 0.3) if signal else 0.5
                 for a in range(3)]
        values.append(sum(p * m for p, m in zip(pi, means)))
    return sum(values) / 3


def test_learned_policy_beats_uniform_on_held_out_rows():
    rows = _simulate(n=4000, seed=7)
    result = pl.learn_policy(rows, reward_bounds=(0.0, 1.0))
    assert result["estimable"] is True, result["reasons"]
    assert result["adopt"] is True
    # The bias feature is constant within every row, so its theta
    # component is unidentifiable and frozen at the incumbent.
    assert result["constant_features"] == ["bias"]
    assert result["learned_theta"][1] == 0.0
    assert result["learned_theta"][0] > 2.0
    # Measured values on this deterministic fixture; the theta
    # tolerance allows for BLAS variation across NumPy versions.
    assert result["learned_theta"][0] == pytest.approx(
        3.1792455, abs=1e-6)
    true_learned = _true_value(result["learned_theta"])
    assert true_learned == pytest.approx(0.7616, abs=1e-3)
    assert _true_value([0.0, 0.0]) == pytest.approx(0.4667, abs=1e-3)
    learned = result["learned_policy"]
    low, high = learned["ci95"]
    assert low <= true_learned <= high
    assert learned["value"] == pytest.approx(0.7532, abs=1e-3)
    diff = result["difference"]
    assert diff["value"] == pytest.approx(0.2959, abs=1e-3)
    assert diff["ci95"][0] > 0.25
    assert diff["ci95"][0] <= true_learned - 0.4666667 <= diff["ci95"][1]
    split = result["diagnostics"]["split"]
    assert split["learn_rows"] + split["eval_rows"] == 4000
    assert result["learning"]["capped_row_fraction"] == 0.0


def test_null_world_does_not_adopt_noise():
    rows = _simulate(n=2000, seed=3, signal=False)
    result = pl.learn_policy(rows, reward_bounds=(0.0, 1.0))
    assert result["estimable"] is True, result["reasons"]
    assert result["adopt"] is False
    low, high = result["difference"]["ci95"]
    assert low <= 0.0 <= high
    assert result["reasons"]


def test_false_adoption_and_coverage_over_seeded_reps():
    # Deterministic seeds. Under the null the gate must almost
    # never adopt; under signal it must adopt, and the held-out
    # interval for the learned policy must cover that policy's
    # exact true value at close to the nominal rate. The learned
    # theta changes per repetition, so coverage is checked against
    # each repetition's own true value.
    reps = 20
    false_adoptions = 0
    for seed in range(reps):
        result = pl.learn_policy(
            _simulate(n=1000, seed=500 + seed, signal=False),
            reward_bounds=(0.0, 1.0), iterations=150)
        false_adoptions += bool(result["adopt"])
    assert false_adoptions <= 2
    covered = 0
    adopted = 0
    true_values = []
    for seed in range(reps):
        result = pl.learn_policy(
            _simulate(n=1200, seed=900 + seed),
            reward_bounds=(0.0, 1.0), iterations=150)
        assert result["estimable"] is True, result["reasons"]
        adopted += bool(result["adopt"])
        truth = _true_value(result["learned_theta"])
        true_values.append(truth)
        low, high = result["learned_policy"]["ci95"]
        covered += low <= truth <= high
    assert adopted >= 18
    assert covered >= 16
    assert sum(true_values) / reps > 0.70


def test_learning_is_deterministic_and_order_invariant():
    rows = _simulate(n=1600, seed=21)
    first = pl.learn_policy(rows, reward_bounds=(0.0, 1.0),
                            iterations=150)
    again = pl.learn_policy(list(rows), reward_bounds=(0.0, 1.0),
                            iterations=150)
    reversed_rows = pl.learn_policy(
        list(reversed(rows)), reward_bounds=(0.0, 1.0),
        iterations=150)
    assert first["learned_theta"] == again["learned_theta"]
    # The split and the folds hash cluster ids, so row order
    # cannot move a row across the honesty boundary.
    assert reversed_rows["learned_theta"] == pytest.approx(
        first["learned_theta"], abs=1e-9)
    assert reversed_rows["difference"]["value"] == pytest.approx(
        first["difference"]["value"], abs=1e-9)
    assert reversed_rows["adopt"] == first["adopt"]


def test_cluster_split_keeps_learners_on_one_side():
    rows = _simulate(n=3000, seed=5, clusters=60)
    result = pl.learn_policy(rows, reward_bounds=(0.0, 1.0),
                             iterations=150)
    assert result["estimable"] is True, result["reasons"]
    split = result["diagnostics"]["split"]
    assert split["learn_clusters"] + split["eval_clusters"] == 60
    assert result["difference"]["n_clusters"] == split["eval_clusters"]
    # A single learner's log has one cluster: no honest verdict.
    single = _simulate(n=2000, seed=5, clusters=1)
    refused = pl.learn_policy(single, reward_bounds=(0.0, 1.0))
    assert refused["adopt"] is False
    assert refused["learned_policy"] is None
    assert any("clusters" in r for r in refused["reasons"])


def test_margin_can_block_adoption():
    rows = _simulate(n=2000, seed=7)
    result = pl.learn_policy(rows, reward_bounds=(0.0, 1.0),
                             margin=0.5)
    assert result["estimable"] is True
    assert result["adopt"] is False
    assert result["difference"]["value"] > 0.2


def test_evaluate_fixed_contextual_policy_recovers_truth():
    rows = _simulate(n=4000, seed=11)
    result = pl.evaluate_contextual_policy(
        rows, [3.0, 0.0], reward_bounds=(0.0, 1.0))
    assert result["estimable"] is True, result["reasons"]
    truth = _true_value([3.0, 0.0])
    assert truth == pytest.approx(0.7547, abs=1e-3)
    low, high = result["ci95"]
    assert low <= truth <= high
    assert result["value"] == pytest.approx(0.7464, abs=1e-3)


def test_gate_refuses_unidentified_or_corrupt_logs():
    def run(mutate, **kwargs):
        rows = _simulate(n=800, seed=7)
        mutate(rows)
        return pl.learn_policy(rows, reward_bounds=(0.0, 1.0),
                               iterations=50, **kwargs)

    cases = [
        # Context recorded after exposure is leakage.
        (lambda r: r[0].update(context_ts=NOW + 10 ** 6),
         "leakage"),
        # Outcome before exposure is leakage.
        (lambda r: r[0].update(outcome_ts=NOW - 1), "leakage"),
        # Duplicate attempt id inflates the sample.
        (lambda r: r[1].update(attempt_id=r[0]["attempt_id"]),
         "duplicate"),
        # Boolean and string rewards are never coerced.
        (lambda r: r[0].update(reward=True), "finite"),
        (lambda r: r[0].update(reward="1"), "finite"),
        # Reward outside the declared bounds.
        (lambda r: r[0].update(reward=1.5), "bounds"),
        # Candidate propensities must sum to 1.
        (lambda r: r[0]["candidates"][0].update(
            logging_probability=0.9), "sum to 1"),
        # Zero logging mass on a candidate the softmax policy
        # would still pick is zero support.
        (lambda r: [c.update(logging_probability=p) for c, p in
                    zip(r[0]["candidates"], (0.5, 0.5, 0.0))],
         "zero support"),
        # Chosen action outside the candidate set.
        (lambda r: r[0].update(action=99), "not among"),
        # Mixed feature versions: one theta, two layouts.
        (lambda r: r[0].update(feature_version="synthetic-v2"),
         "feature versions"),
        # String context values are never coerced.
        (lambda r: r[0]["candidates"][0].update(
            context=["1", 1.0]), "context"),
        # Uncheckable propensity Monte Carlo error.
        (lambda r: r[0].pop("logging_probability_samples"),
         "uncheckable"),
        # A recorded MC error contradicting its sample count.
        (lambda r: r[0].update(logging_probability_se=0.0,
                               logging_probability_samples=10),
         "inconsistent"),
        # Half-declared clusters.
        (lambda r: r[0].update(cluster_id="learner-1"),
         "half-declared"),
    ]
    for mutate, fragment in cases:
        result = run(mutate)
        assert result["estimable"] is False, fragment
        assert result["adopt"] is False
        assert result["learned_policy"] is None
        assert result["difference"] is None
        assert any(fragment in reason
                   for reason in result["reasons"]), (
            fragment, result["reasons"])


def test_gate_refuses_policy_without_support():
    # Logging almost never serves action 2, but the uniform
    # incumbent puts a third of its mass there: the potential
    # weight exceeds the hard cap even on rows where action 2 was
    # not chosen, so the comparison is not identified.
    rows = _simulate(n=2000, seed=7, logging=(0.495, 0.495, 0.01))
    for row in rows:
        # Enough Monte Carlo samples that the small propensity is
        # itself measured accurately: support, not MC error, is
        # what must refuse this log.
        row["logging_probability_samples"] = 10_000_000
    result = pl.learn_policy(rows, reward_bounds=(0.0, 1.0),
                             iterations=50)
    assert result["estimable"] is False
    assert result["adopt"] is False
    assert result["learned_policy"] is None
    assert any("support" in r for r in result["reasons"])


def test_thin_log_refuses_without_a_value():
    rows = _simulate(n=40, seed=7)
    result = pl.learn_policy(rows, reward_bounds=(0.0, 1.0))
    assert result["adopt"] is False
    assert result["learned_theta"] is None
    assert result["difference"] is None
    assert any("too thin" in r for r in result["reasons"])


def test_caller_errors_raise():
    rows = _simulate(n=200, seed=7)
    for kwargs in ({"temperature": 0.0}, {"temperature": "1"},
                   {"penalty": -1.0}, {"margin": float("nan")},
                   {"folds": 1}, {"ridge_lambda": 0.0},
                   {"iterations": 0}, {"learning_rate": -0.1},
                   {"learn_fraction": 1.0},
                   {"reward_bounds": (1.0, 0.0)},
                   {"incumbent_theta": [0.0]},
                   {"incumbent_theta": [0.0, "x"]}):
        with pytest.raises(ValueError):
            pl.learn_policy(rows, **kwargs)
    with pytest.raises(ValueError):
        pl.evaluate_contextual_policy(rows, [0.0])
    with pytest.raises(ValueError):
        pl.softmax_policy_probabilities([[1.0, 1.0]], [0.0, True])


def test_adapter_reads_real_recommendation_records():
    record = bandit.build_recommendation(
        st.migrate_state({}), problems.load()[:6],
        now=NOW, seed=5, samples=100000)
    rows = pl.contextual_rows([record], {
        record["id"]: {"attempt_id": "att-1", "reward": 1.0,
                       "outcome_ts": NOW + 3600.0,
                       "cluster_id": "learner-1"}})
    assert len(rows) == 1
    row = rows[0]
    assert row["action"] == record["selected_problem_id"]
    assert row["feature_version"] == bandit.FEATURE_VERSION
    assert row["feature_names"] == bandit.FEATURES
    assert row["logging_probability_samples"] == 100000
    assert len(row["candidates"]) == 6
    total = sum(c["logging_probability"] for c in row["candidates"])
    assert total == pytest.approx(1.0, abs=1e-9)
    # One real row parses cleanly and then refuses on thinness,
    # with no numeric value: the gate, not a fabricated score.
    result = pl.learn_policy(rows, reward_bounds=(0.0, 1.0))
    assert result["adopt"] is False
    assert result["difference"] is None
    assert any("too thin" in r for r in result["reasons"])
    assert not any("invalid rows" in r for r in result["reasons"])
    with pytest.raises(ValueError, match="unknown"):
        pl.contextual_rows([record], {"rec-nope": {
            "attempt_id": "a", "reward": 1.0, "outcome_ts": NOW}})
    with pytest.raises(ValueError, match="duplicate"):
        pl.contextual_rows([record, copy.deepcopy(record)], {})


def test_degenerate_logs_refuse_instead_of_crashing():
    # One cluster cannot be cross-fitted.
    result = pl.evaluate_contextual_policy(
        _simulate(n=100, seed=1, clusters=1), [0.0, 0.0])
    assert result["estimable"] is False
    assert result["value"] is None
    assert any("single cluster" in r for r in result["reasons"])
    # Feature names that disagree with the context dimension are a
    # named refusal, not an index error.
    rows = _simulate(n=100, seed=1)
    for row in rows:
        row["feature_names"] = ["only"]
    result = pl.learn_policy(rows)
    assert result["estimable"] is False
    assert any("feature_names length" in r
               for r in result["reasons"])
    # Empty and thin logs refuse with no value.
    assert pl.evaluate_contextual_policy(
        [], [0.0, 0.0])["value"] is None
    thin = pl.evaluate_contextual_policy(
        _simulate(n=10, seed=1), [0.0, 0.0])
    assert thin["estimable"] is False
    assert any("too few rows" in r for r in thin["reasons"])


def test_objective_gradient_refuses_non_finite_scores():
    rows = _simulate(n=60, seed=7)
    parsed, reasons, _ = pl._validate_rows(rows, (0.0, 1.0))
    assert not reasons
    blocks = pl._blocks(
        parsed, [[0.5] * len(r["propensities"]) for r in parsed])
    incumbent = pl.np.zeros(2)
    free_mask = pl.np.ones(2)
    for bad_theta in (
            [1e308, 0.0],
            [float("inf"), 0.0],
            [float("nan"), 0.0]):
        with pytest.raises(ValueError, match="non-finite"):
            pl._objective_gradient(
                bad_theta, blocks, len(parsed), incumbent,
                1e-2, 0.0, None, free_mask)
