"""Stage 3 GB21: decision quality guardrails.

A policy can raise a proxy metric by repeatedly selecting easy or
high-frequency tags while neglecting rare topics, difficult
questions, or actual transfer. These tests pin the pre-registered
guardrail metrics (distinct topics, maximum days without practice
by topic, eligible Hard and rare-topic exposure, repeated
problem-family rate, acceptance and completion, calibration by
strata) on a hand-computed fixture, pin the honest not_measured
behavior when real logs or recorded fields are absent, and check
the seeded simulated trajectories, which are labeled simulated
everywhere and never presented as observed outcomes.
"""

import pytest

from grindbandit import problems
from grindbandit.research import guardrails as gr


def _hand_events():
    """Four picks over a 10-day window, hand-computed below.

    Universe: array, dp, trie (trie is the rare topic).
    Day 0: Easy array, family hash, Hard and rare both eligible,
           accepted, completed, predicted 0.8, solved.
    Day 2: Medium array+dp, family hash again, Hard eligible,
           rare not eligible, accepted, completed,
           predicted 0.6, not solved.
    Day 5: Hard dp, family knapsack, Hard and rare eligible,
           not accepted, not completed, predicted 0.4, solved.
    Day 9: Easy array, family two-pointer, neither eligible,
           accepted, completed, predicted 0.9, solved.
    """
    return [
        {"day": 0.0, "topics": ["array"], "difficulty": "Easy",
         "family": "hash", "eligible_hard": True, "eligible_rare": True,
         "accepted": True, "completed": True,
         "predicted_prob": 0.8, "solved": True},
        {"day": 2.0, "topics": ["array", "dp"], "difficulty": "Medium",
         "family": "hash", "eligible_hard": True, "eligible_rare": False,
         "accepted": True, "completed": True,
         "predicted_prob": 0.6, "solved": False},
        {"day": 5.0, "topics": ["dp"], "difficulty": "Hard",
         "family": "knapsack", "eligible_hard": True,
         "eligible_rare": True, "accepted": False, "completed": False,
         "predicted_prob": 0.4, "solved": True},
        {"day": 9.0, "topics": ["array"], "difficulty": "Easy",
         "family": "two-pointer", "eligible_hard": False,
         "eligible_rare": False, "accepted": True, "completed": True,
         "predicted_prob": 0.9, "solved": True},
    ]


def test_stage3_grind_bandit_21_known_answer_guardrail_metrics():
    report = gr.sequence_metrics(
        _hand_events(),
        topic_universe=["array", "dp", "trie"],
        rare={"trie"},
        window_start_day=0.0,
        window_end_day=10.0,
        source="simulated",
    )
    assert report["source"] == "simulated"
    assert report["n_picks"] == 4
    assert report["distinct_topics_attempted"] == 2
    assert report["topic_coverage_fraction"] == pytest.approx(2 / 3)
    # array practiced days 0, 2, 9: gaps 0, 2, 7, 1 -> max 7.
    # dp practiced days 2, 5: gaps 2, 3, 5 -> max 5.
    # trie never practiced: the full 10-day window.
    assert report["max_days_without_practice_by_topic"] == {
        "array": 7.0, "dp": 5.0, "trie": 10.0}
    assert report["max_days_without_practice"] == 10.0
    # Starved means over the pre-registered 14-day ceiling, which
    # a 10-day window cannot reach.
    assert report["starved_topics"] == []
    # Hard eligible on 3 steps, picked once. Rare eligible on
    # 2 steps, picked never.
    assert report["eligible_hard_exposure_fraction"] == pytest.approx(1 / 3)
    assert report["eligible_rare_exposure_fraction"] == 0.0
    # Families hash, hash, knapsack, two-pointer: one repeat in
    # the three picks after the first.
    assert report["repeated_problem_family_rate"] == pytest.approx(1 / 3)
    assert report["acceptance_rate"] == pytest.approx(0.75)
    assert report["completion_rate"] == pytest.approx(0.75)
    by_difficulty = {row["stratum"]: row
                     for row in report["calibration_by_difficulty"]}
    assert by_difficulty["Easy"]["n"] == 2
    assert by_difficulty["Easy"]["mean_predicted"] == pytest.approx(0.85)
    assert by_difficulty["Easy"]["observed_rate"] == 1.0
    assert by_difficulty["Easy"]["abs_gap"] == pytest.approx(0.15)
    assert by_difficulty["Hard"]["abs_gap"] == pytest.approx(0.6)
    by_rarity = {row["stratum"]: row
                 for row in report["calibration_by_rarity"]}
    assert by_rarity["common_topic"]["n"] == 4
    assert "rare_topic" not in by_rarity
    assert report["not_measured"] == []


def test_stage3_grind_bandit_21_missing_fields_are_not_measured():
    """No eligibility, acceptance, completion, or prediction
    recorded: those metrics report not_measured, never a
    fabricated denominator or a zero dressed as a measurement."""
    events = [
        {"day": 0.0, "topics": ["array"], "difficulty": "Easy",
         "family": "hash", "solved": True},
        {"day": 1.0, "topics": ["array"], "difficulty": "Easy",
         "family": "hash", "solved": False},
    ]
    report = gr.sequence_metrics(
        events, topic_universe=["array", "dp"], rare={"dp"},
        window_start_day=0.0, window_end_day=2.0, source="observed")
    assert report["eligible_hard_exposure_fraction"] is None
    assert report["eligible_rare_exposure_fraction"] is None
    assert report["acceptance_rate"] is None
    assert report["completion_rate"] is None
    assert report["calibration_by_difficulty"] is None
    assert set(report["not_measured"]) == {
        "eligible_hard_exposure_fraction",
        "eligible_rare_exposure_fraction",
        "acceptance_rate", "completion_rate", "calibration"}


def test_stage3_grind_bandit_21_collapse_flags_fire_on_degenerate_policy():
    """The failure mode GB21 exists to catch: 25 picks of one easy
    common topic, one repeated family, Hard and rare topics
    eligible throughout and never touched, predictions far above
    outcomes. Every pre-registered flag must fire and name itself,
    so the collapse cannot hide inside an average."""
    events = [
        {"day": float(i), "topics": ["array"], "difficulty": "Easy",
         "family": "hash", "eligible_hard": True, "eligible_rare": True,
         "accepted": i % 4 == 0, "completed": i % 4 == 0,
         "predicted_prob": 0.9, "solved": False}
        for i in range(25)
    ]
    report = gr.sequence_metrics(
        events, topic_universe=["array", "dp", "trie"], rare={"trie"},
        window_start_day=0.0, window_end_day=25.0, source="simulated")
    flags = {flag["flag"] for flag in report["flags"]}
    assert flags == {
        "coverage", "starvation", "hard_exposure", "rare_exposure",
        "repetition", "calibration", "acceptance"}
    for flag in report["flags"]:
        assert flag["detail"]


def test_stage3_grind_bandit_21_observed_requires_real_logs():
    """No real log supplied: observed guardrails are not_measured.
    A real log shape is measured from its own entries, with
    calibration and completion honestly not_measured because the
    log records neither solve predictions nor completion."""
    bank = problems.load()
    empty = gr.observed_guardrails({"log": [], "recommendations": []}, bank)
    assert empty["source"] == "observed"
    assert empty["status"] == "not_measured"

    state = {"log": [
        {"ts": 1_750_000_000.0, "problem_id": 1, "difficulty": "Easy",
         "topics": ["array", "hash-table"], "solved": True},
        {"ts": 1_750_000_000.0 + 3 * 86400.0, "problem_id": 2,
         "difficulty": "Medium", "topics": ["array"], "solved": False},
    ], "recommendations": []}
    report = gr.observed_guardrails(state, bank)
    assert report["source"] == "observed"
    assert report["status"] == "measured"
    assert report["distinct_topics_attempted"] == 2
    assert "calibration" in report["not_measured"]
    assert "completion_rate" in report["not_measured"]
    assert "acceptance_rate" in report["not_measured"]


def test_stage3_grind_bandit_21_rare_topics_from_bank():
    bank = problems.load()
    rare = gr.rare_topics(bank)
    # Rare is pre-registered as at most 5 bank problems per topic.
    assert rare == {"shortest-path", "union-find", "sliding-window",
                    "topological-sort", "intervals", "trie"}


def test_stage3_grind_bandit_21_simulated_trajectories_labeled_and_deterministic():
    first = gr.simulate_trajectory("lints", seed=7, days=14)
    again = gr.simulate_trajectory("lints", seed=7, days=14)
    assert first == again
    assert first["source"] == "simulated"
    assert first["policy"] == "lints"
    assert first["policy_version"]
    assert first["n_picks"] > 0
    assert first["distinct_topics_attempted"] >= 1
    # The simulator has no refusal model, so acceptance and
    # completion stay not_measured even in simulation.
    assert "acceptance_rate" in first["not_measured"]
    assert "completion_rate" in first["not_measured"]


def test_stage3_grind_bandit_21_study_reports_tradeoff_explicitly():
    """The study compares every registered policy on seeded
    simulated trajectories and, because the baseline diagnostics
    are part of the report, states whether a constrained variant
    was warranted. Whatever the verdict, the transfer trade-off
    of any constraint is a named field, never buried."""
    report = gr.run_study(seeds=range(4), days=14)
    assert report["source"] == "simulated"
    assert report["observed"]["status"] == "not_measured"
    policies = {row["policy"] for row in report["rows"]}
    assert "lints" in policies
    for row in report["rows"]:
        assert row["source"] == "simulated"
        assert "transfer_proxy_mean" in row
        assert "flags" in row
    assert "constrained_experiment" in report
    experiment = report["constrained_experiment"]
    assert experiment["warranted"] in (True, False)
    if experiment["warranted"]:
        assert "transfer_tradeoff" in experiment
        assert experiment["policy_version"] != report["policy_version"]
