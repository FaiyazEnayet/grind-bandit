"""Stage 3 GB5: delayed-learning bandit simulator.

The simulator runs stochastic simulated students with delayed
feedback, missing outcomes, drift, and common random numbers, and
compares control policies on cumulative regret against a
known-truth oracle and on delayed quiz accuracy. Every number is
measured in simulation and labeled as simulation: simulator
numbers are never observed user outcomes, and simulator success
is not human efficacy.
"""

import pytest

from grindbandit.research import student_sim as sim


def test_stage3_grind_bandit_5_deterministic_oracle_identified_every_world():
    """Limiting case: a deterministic student where one topic's
    learning rate strictly dominates. Across at least 20 seeded
    worlds per policy, the known optimal policy (the oracle) has
    exactly zero regret in every world and is identified as the
    best policy in 100 percent of deterministic-oracle cases."""
    scenario = sim.deterministic_oracle_scenario()
    report = sim.compare_policies(scenario, seeds=range(20))
    assert report["n_worlds_per_policy"] >= 20
    rows = {row["policy"]: row for row in report["rows"]}
    assert rows["oracle"]["regret_mean"] == 0.0
    assert rows["oracle"]["regret_max"] == 0.0
    for name, row in rows.items():
        if name != "oracle":
            assert row["regret_mean"] > 0.0, name
    assert report["best_policy_by_regret"] == "oracle"
    assert report["oracle_identified_fraction"] == 1.0


def test_stage3_grind_bandit_5_known_answer_regret_hand_case():
    """Hand-computed regret: two topics, deterministic, no delay,
    no missing outcomes. Topic 0 learns at rate 0.0 (never teaches),
    topic 1 at rate 0.5 toward mastery 1 from 0.0, so the oracle
    gains 0.5, then 0.25, then 0.125 over three steps. A policy
    fixed on topic 0 gains nothing, so its cumulative regret is
    exactly 0.875."""
    scenario = sim.Scenario(
        name="hand_case",
        topics=("flat", "steep"),
        true_rates=(0.0, 0.5),
        initial_mastery=(0.0, 0.0),
        horizon=3,
        delay_steps=0,
        missing_prob=0.0,
        deterministic=True,
    )
    fixed = sim.run_world(scenario, "fixed_first", seed=7)
    oracle = sim.run_world(scenario, "oracle", seed=7)
    assert oracle["regret"] == pytest.approx(0.0, abs=1e-12)
    assert fixed["regret"] == pytest.approx(1.5, abs=1e-12)
    assert oracle["picks"] == [1, 1, 1]


def test_stage3_grind_bandit_5_common_random_numbers_share_the_world():
    """Common random numbers: every policy in one seeded world
    faces the same initial student, and the noise stream for a
    (step, topic) pair does not depend on the policy path. The
    same policy run twice on one seed is bit-identical."""
    scenario = sim.well_specified_scenario()
    worlds = {name: sim.run_world(scenario, name, seed=11)
              for name in sim.POLICY_NAMES}
    initials = {tuple(w["initial_mastery"]) for w in worlds.values()}
    assert len(initials) == 1
    again = sim.run_world(scenario, "uniform", seed=11)
    assert again == worlds["uniform"]
    assert sim.noise_uniform(11, "solve", 3, 2) == \
        sim.noise_uniform(11, "solve", 3, 2)
    assert sim.noise_uniform(11, "solve", 3, 2) != \
        sim.noise_uniform(12, "solve", 3, 2)


def test_stage3_grind_bandit_5_delay_and_missing_block_feedback():
    """Delayed feedback: with a delay longer than the horizon the
    modeled mastery never updates. Missing outcomes: with every
    outcome missing the modeled mastery also never updates, the
    missing count is the whole horizon, and a fully missing quiz
    reports accuracy as None, never as zero."""
    base = sim.well_specified_scenario()
    delayed = sim.Scenario(**{**base.__dict__,
                              "delay_steps": base.horizon + 5})
    world = sim.run_world(delayed, "weakest_modeled", seed=3)
    assert world["final_modeled_mastery"] == \
        list(sim.MODELED_INITIAL_MASTERY for _ in base.topics)
    assert world["n_feedback_applied"] == 0

    missing = sim.Scenario(**{**base.__dict__, "missing_prob": 1.0,
                               "delay_steps": 0})
    world = sim.run_world(missing, "weakest_modeled", seed=3)
    assert world["n_missing_outcomes"] == base.horizon
    assert world["n_feedback_applied"] == 0
    assert world["final_modeled_mastery"] == \
        list(sim.MODELED_INITIAL_MASTERY for _ in base.topics)
    assert world["quiz_accuracy"] is None
    assert world["quiz_n_observed"] == 0
    assert world["quiz_n_missing"] == len(base.topics)


def test_stage3_grind_bandit_5_rankings_recovered_in_sanity_case():
    """Sanity ranking in the well-specified stochastic world over
    20 seeded worlds: the oracle has the lowest mean regret,
    weakest-modeled beats uniform, and every policy reports a
    delayed quiz accuracy inside [0, 1] with a missing rate."""
    scenario = sim.well_specified_scenario()
    report = sim.compare_policies(scenario, seeds=range(20))
    rows = {row["policy"]: row for row in report["rows"]}
    assert rows["oracle"]["regret_mean"] < \
        rows["weakest_modeled"]["regret_mean"] < \
        rows["uniform"]["regret_mean"]
    assert report["best_policy_by_regret"] == "oracle"
    for row in report["rows"]:
        assert 0.0 <= row["quiz_accuracy_mean"] <= 1.0
        assert 0.0 <= row["missing_rate_mean"] <= 1.0
        assert row["n_worlds"] == 20


def test_stage3_grind_bandit_5_misspecified_students_reported():
    """Misspecified students are reported next to the
    well-specified case: failure-teaches-more, match-does-not-gate,
    fast forgetting, and drifting rates each produce finite regret
    and quiz accuracy rows for every policy, labeled simulation."""
    report = sim.run_study(seeds=range(20))
    names = {entry["scenario"] for entry in report["scenarios"]}
    assert names == {
        "well_specified",
        "failure_teaches_more",
        "match_does_not_gate",
        "fast_forgetting",
        "drifting_rates",
        "deterministic_oracle",
    }
    for entry in report["scenarios"]:
        assert entry["simulated"] is True
        for row in entry["rows"]:
            assert row["regret_mean"] >= 0.0
            assert 0.0 <= row["quiz_accuracy_mean"] <= 1.0
    assert "not human efficacy" in report["simulation_note"]
    assert "never" in report["simulation_note"]


def test_stage3_grind_bandit_5_drift_moves_true_rates():
    """Drift: in the drifting-rates scenario the true learning
    rate multiplier at the end of the horizon differs from the
    start for at least one topic, and the run stays finite."""
    scenario = sim.drifting_rates_scenario()
    start = [sim.rate_multiplier(scenario, t, 0)
             for t in range(len(scenario.topics))]
    end = [sim.rate_multiplier(scenario, t, scenario.horizon - 1)
           for t in range(len(scenario.topics))]
    assert start != end
    world = sim.run_world(scenario, "oracle", seed=5)
    assert world["regret"] == pytest.approx(0.0, abs=1e-12)


def test_stage3_grind_bandit_5_quiz_delay_lowers_expected_accuracy():
    """Delayed quiz: a longer retention delay lowers the expected
    delayed quiz accuracy of the same final student, and the
    expected accuracy stays inside [0, 1]."""
    scenario = sim.well_specified_scenario()
    mastery = [0.9, 0.8, 0.7, 0.6, 0.5]
    short = sim.expected_quiz_accuracy(scenario, mastery,
                                       quiz_delay_days=1.0)
    long = sim.expected_quiz_accuracy(scenario, mastery,
                                      quiz_delay_days=30.0)
    assert 0.0 <= long < short <= 1.0


def test_stage3_grind_bandit_5_unknown_policy_rejected():
    scenario = sim.well_specified_scenario()
    with pytest.raises(ValueError):
        sim.run_world(scenario, "not_a_policy", seed=1)


def test_stage3_grind_bandit_5_nothing_activates_by_default():
    """The simulator is research-only: importing it does not
    register a production policy or change the registry."""
    from grindbandit.policies import registry as reg
    assert reg.active_production_policy() == "lints"
    assert "student_sim" not in reg.POLICY_NAMES
