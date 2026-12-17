"""Delayed-learning bandit simulator (research only).

Policy comparisons in this repo run inside simulated worlds, but
until now no module isolated the delayed-learning mechanics
themselves. This simulator does: stochastic simulated students
with per-topic true mastery, feedback that reaches the policy
only after a delay, outcomes that can be missing, true learning
rates that can drift over the horizon, and common random numbers
so every policy in one seeded world faces the same student and
the same noise streams. Because the ground truth is known, the
comparison has a right answer to check against: cumulative
pseudo-regret against a known-truth oracle, and delayed quiz
accuracy after a retention delay.

Everything here is measured in simulation and labeled as
simulation. Simulator numbers are never observed user outcomes,
and simulator success is not human efficacy. Nothing in this
module activates by default: production selection, mastery, and
rewards are untouched, and no policy here is registered for live
use.

The simulated world, predeclared before any result was looked at:
- Five topics (array, string, dp, graph, backtracking). A
  simulated student starts strong on array and string (true
  mastery about 0.8), weak on dp, graph, and backtracking (about
  0.3 to 0.4), with per-world noise of plus or minus 0.1 drawn
  from the world's common random numbers.
- Each topic has a true learning rate. Practicing a topic gains
  rate times headroom (1 minus true mastery), gated by difficulty
  match (1 minus a quarter of the level gap between the topic's
  difficulty and the level the student's mastery implies) when
  the scenario says match gates learning, scaled by
  the outcome factor (a solve teaches at full rate, a failure at
  the scenario's failure factor), by a mean-one noise multiplier,
  and by the topic's drift multiplier at that step.
- The solve chance is sigmoid(2 times (mastery minus 0.5) minus a
  per-topic difficulty offset): easy topics solve often, hard
  topics rarely, at the same mastery.
- Feedback is delayed: the policy learns an outcome only
  ``delay_steps`` after the attempt, and an outcome is missing
  with the scenario's missing probability. A missing outcome is
  never counted as a failure; it simply never arrives. The
  modeled mastery the policies see starts at 0.5 on every topic
  and moves only on feedback that actually arrives.
- After the horizon, a delayed quiz asks one question per topic
  after ``quiz_delay_days`` of forgetting (retained mastery decays
  toward zero with the scenario's half-life). Quiz outcomes can
  also be missing; quiz accuracy is reported over observed quiz
  outcomes only, and is None when none were observed.

Controls compared on identical worlds:
- ``oracle``: picks the topic with the highest known-truth
  expected gain at each step. Its pseudo-regret is zero by
  construction; the check is that the other controls accumulate
  positive regret and that the ranking is recovered.
- ``weakest_modeled``: picks the lowest modeled mastery, the
  modeled counterpart of weakest-topic practice.
- ``thompson_beta``: noncontextual Thompson sampling over solve
  outcomes only, one Beta per topic, no mastery model.
- ``uniform``: seeded uniform choice over topics.
- ``fixed_first``: always the first topic, a degenerate control
  for known-answer checks.

Misspecified students break one modeled assumption at a time:
failure teaches more than success, difficulty match does not
gate learning, forgetting is fast, or true rates drift (the best
topic at the start is no longer the best at the end). The
deterministic-oracle scenario is the limiting case: a
deterministic student, no missing outcomes, no noise, and one
topic whose learning rate strictly dominates, so the optimal
policy is known exactly and must be identified in every world.

Run the study with ``python -m grindbandit.research.student_sim``.
"""

from __future__ import annotations

import hashlib
import math
import random
import statistics
from dataclasses import dataclass

SIMULATION_NOTE = (
    "Simulation validates the comparison machinery only. Every "
    "number here is measured in simulation, never an observed "
    "user outcome, and simulator success is not human efficacy: "
    "no policy is promoted on a simulation result."
)

POLICY_NAMES = ("oracle", "weakest_modeled", "thompson_beta",
                "uniform", "fixed_first")

# Modeled mastery every policy starts from, on every topic. The
# modeled update assumes a solve teaches and a failure barely
# moves mastery, which is exactly the assumption the misspecified
# scenarios break.
MODELED_INITIAL_MASTERY = 0.5
MODELED_SOLVE_STEP = 0.10
MODELED_FAIL_STEP = 0.05

_DEFAULT_TOPICS = ("array", "string", "dp", "graph", "backtracking")
_DEFAULT_BASE_MASTERY = (0.8, 0.8, 0.3, 0.35, 0.4)
_DEFAULT_RATES = (0.04, 0.05, 0.12, 0.09, 0.07)
# Difficulty level per topic (0 easy, 1 medium, 2 hard) and the
# matching solve-probability offset.
_DEFAULT_DIFFICULTY_LEVELS = (0, 0, 2, 2, 1)
_DEFAULT_DIFFICULTY_OFFSETS = (-0.5, -0.3, 0.6, 0.4, 0.5)


@dataclass(frozen=True)
class Scenario:
    """One predeclared simulated world family.

    ``true_rates`` is the per-topic learning rate at full match
    and full outcome factor. ``initial_mastery`` fixes the
    student's starting true mastery; when None it is drawn per
    world around ``base_mastery``. ``drift_end_multipliers``
    linearly moves each topic's rate multiplier from 1.0 at the
    first step to the given value at the last step.
    """

    name: str
    topics: tuple = _DEFAULT_TOPICS
    true_rates: tuple = _DEFAULT_RATES
    base_mastery: tuple = _DEFAULT_BASE_MASTERY
    initial_mastery: tuple | None = None
    difficulty_levels: tuple | None = None
    difficulty_offsets: tuple | None = None
    horizon: int = 40
    delay_steps: int = 3
    missing_prob: float = 0.1
    quiz_delay_days: float = 7.0
    forgetting_half_life_days: float = 30.0
    fail_factor: float = 0.2
    match_gating: bool = False
    drift_end_multipliers: tuple | None = None
    deterministic: bool = False

    def levels(self) -> tuple:
        if self.difficulty_levels is not None:
            return self.difficulty_levels
        if len(self.topics) == len(_DEFAULT_DIFFICULTY_LEVELS):
            return _DEFAULT_DIFFICULTY_LEVELS
        return tuple(1 for _ in self.topics)

    def offsets(self) -> tuple:
        if self.difficulty_offsets is not None:
            return self.difficulty_offsets
        if len(self.topics) == len(_DEFAULT_DIFFICULTY_OFFSETS):
            return _DEFAULT_DIFFICULTY_OFFSETS
        return tuple(0.0 for _ in self.topics)


def well_specified_scenario() -> Scenario:
    """The modeled assumptions hold: match gates learning, a
    failure teaches a fifth of a solve, forgetting is slow, rates
    do not drift, feedback is delayed 3 steps, and a tenth of
    outcomes go missing."""
    return Scenario(name="well_specified", match_gating=True)


def failure_teaches_more_scenario() -> Scenario:
    """Misspecified: a failure teaches 1.6 times a solve, while
    the modeled update still credits solves."""
    return Scenario(name="failure_teaches_more", match_gating=True,
                    fail_factor=1.6)


def match_does_not_gate_scenario() -> Scenario:
    """Misspecified: difficulty match does not gate learning, so
    hard problems on weak topics teach at full rate."""
    return Scenario(name="match_does_not_gate", match_gating=False)


def fast_forgetting_scenario() -> Scenario:
    """Misspecified: the retention half-life is 3 days, not the
    modeled 30, so the delayed quiz mostly measures forgetting."""
    return Scenario(name="fast_forgetting", match_gating=True,
                    forgetting_half_life_days=3.0)


def drifting_rates_scenario() -> Scenario:
    """Misspecified: true rates drift over the horizon. dp starts
    as the best topic and collapses; array and backtracking rise,
    so a policy that never rechecks pays for stale beliefs."""
    return Scenario(
        name="drifting_rates", match_gating=True,
        drift_end_multipliers=(2.5, 1.0, 0.15, 0.6, 1.8))


def deterministic_oracle_scenario() -> Scenario:
    """The limiting case: a deterministic student with no noise,
    no missing outcomes, and dp's learning rate strictly
    dominating every other topic at every step of the horizon.
    Marginal gains diminish with headroom, so the greedy oracle
    is the known optimal policy, and it must be identified in
    100 percent of seeded worlds."""
    return Scenario(
        name="deterministic_oracle",
        true_rates=(0.03, 0.03, 0.30, 0.03, 0.03),
        initial_mastery=(0.5, 0.5, 0.5, 0.5, 0.5),
        horizon=20,
        delay_steps=2,
        missing_prob=0.0,
        deterministic=True,
    )


def study_scenarios() -> list[Scenario]:
    return [
        well_specified_scenario(),
        failure_teaches_more_scenario(),
        match_does_not_gate_scenario(),
        fast_forgetting_scenario(),
        drifting_rates_scenario(),
        deterministic_oracle_scenario(),
    ]


def noise_uniform(seed: int, stream: str, step: int, topic: int) -> float:
    """One common-random-number uniform in [0, 1).

    The value depends only on (seed, stream, step, topic), never
    on the policy path, so every policy in a seeded world faces
    the same student and the same noise for the same
    (step, topic) pair. That pairing is what makes the comparison
    a control rather than two independent draws.
    """
    key = f"{seed}|{stream}|{step}|{topic}".encode()
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def solve_probability(scenario: Scenario, topic: int,
                      mastery: float) -> float:
    return _sigmoid(2.0 * (mastery - 0.5)
                    - scenario.offsets()[topic])


def _match_factor(scenario: Scenario, topic: int,
                  mastery: float) -> float:
    if not scenario.match_gating:
        return 1.0
    target = 0 if mastery < 0.4 else (1 if mastery < 0.7 else 2)
    return 1.0 - 0.25 * abs(scenario.levels()[topic] - target)


def rate_multiplier(scenario: Scenario, topic: int, step: int) -> float:
    """The topic's drift multiplier at a step: 1.0 at the first
    step, linearly reaching the scenario's end multiplier at the
    last step. No drift means 1.0 throughout."""
    if scenario.drift_end_multipliers is None:
        return 1.0
    end = scenario.drift_end_multipliers[topic]
    if scenario.horizon <= 1:
        return end
    fraction = step / (scenario.horizon - 1)
    return 1.0 + fraction * (end - 1.0)


def expected_gain(scenario: Scenario, topic: int, mastery: float,
                  step: int) -> float:
    """Known-truth expected mastery gain from practicing a topic
    once: rate times drift times match times headroom times the
    expected outcome factor. In the deterministic limiting case
    the outcome factor is exactly 1."""
    base = (scenario.true_rates[topic]
            * rate_multiplier(scenario, topic, step)
            * _match_factor(scenario, topic, mastery)
            * (1.0 - mastery))
    if scenario.deterministic:
        return base
    p = solve_probability(scenario, topic, mastery)
    return base * (p + (1.0 - p) * scenario.fail_factor)


def expected_quiz_accuracy(scenario: Scenario, mastery,
                           quiz_delay_days: float | None = None) -> float:
    """Expected delayed quiz accuracy for a final student: mean
    solve probability over one quiz question per topic after the
    retention delay decays mastery toward zero."""
    delay = (scenario.quiz_delay_days if quiz_delay_days is None
             else quiz_delay_days)
    retention = 2.0 ** (-delay / scenario.forgetting_half_life_days)
    probs = [solve_probability(scenario, t, mastery[t] * retention)
             for t in range(len(scenario.topics))]
    return sum(probs) / len(probs)


def _initial_mastery(scenario: Scenario, seed: int) -> list[float]:
    if scenario.initial_mastery is not None:
        return list(scenario.initial_mastery)
    values = []
    for t in range(len(scenario.topics)):
        noise = (noise_uniform(seed, "initial", 0, t) - 0.5) * 0.2
        values.append(min(0.95, max(0.05,
                                    scenario.base_mastery[t] + noise)))
    return values


def run_world(scenario: Scenario, policy: str, seed: int) -> dict:
    """One seeded simulator world under one policy.

    Returns the world's pseudo-regret against the known-truth
    oracle, delayed quiz accuracy over observed quiz outcomes
    (None when every quiz outcome is missing), missing-outcome
    counts, and the student and modeled states. The same seed
    gives every policy the same initial student and noise
    streams (common random numbers)."""
    if policy not in POLICY_NAMES:
        raise ValueError(f"unknown policy {policy!r}; "
                         f"expected one of {POLICY_NAMES}")
    n = len(scenario.topics)
    true_mastery = _initial_mastery(scenario, seed)
    initial = list(true_mastery)
    modeled = [MODELED_INITIAL_MASTERY] * n
    beta_solves = [0] * n
    beta_fails = [0] * n
    pending: list[tuple[int, int, bool]] = []  # (due step, topic, solved)
    picks: list[int] = []
    regret = 0.0
    n_missing = 0
    n_applied = 0

    def apply_feedback(topic: int, solved: bool) -> None:
        nonlocal n_applied
        n_applied += 1
        if solved:
            modeled[topic] += MODELED_SOLVE_STEP * (1.0 - modeled[topic])
            beta_solves[topic] += 1
        else:
            modeled[topic] -= MODELED_FAIL_STEP * modeled[topic]
            beta_fails[topic] += 1

    for step in range(scenario.horizon):
        due = [item for item in pending if item[0] <= step]
        pending = [item for item in pending if item[0] > step]
        for _, topic, solved in due:
            apply_feedback(topic, solved)

        gains = [expected_gain(scenario, t, true_mastery[t], step)
                 for t in range(n)]
        if policy == "oracle":
            pick = max(range(n), key=lambda t: (gains[t], -t))
        elif policy == "weakest_modeled":
            pick = min(range(n), key=lambda t: (modeled[t], t))
        elif policy == "uniform":
            pick = int(noise_uniform(seed, "uniform_policy", step, 0) * n)
            pick = min(pick, n - 1)
        elif policy == "fixed_first":
            pick = 0
        else:  # thompson_beta
            rng = random.Random(
                int(noise_uniform(seed, "thompson", step, 0) * 2**31))
            samples = [rng.betavariate(1 + beta_solves[t],
                                       1 + beta_fails[t])
                       for t in range(n)]
            pick = max(range(n), key=lambda t: (samples[t], -t))

        regret += max(gains) - gains[pick]
        picks.append(pick)

        if scenario.deterministic:
            solved = True
            gain = gains[pick]
        else:
            p = solve_probability(scenario, pick, true_mastery[pick])
            solved = noise_uniform(seed, "solve", step, pick) < p
            factor = 1.0 if solved else scenario.fail_factor
            noise = 0.5 + noise_uniform(seed, "gain_noise", step, pick)
            gain = (scenario.true_rates[pick]
                    * rate_multiplier(scenario, pick, step)
                    * _match_factor(scenario, pick, true_mastery[pick])
                    * (1.0 - true_mastery[pick]) * factor * noise)
        true_mastery[pick] = min(1.0, true_mastery[pick] + gain)

        missing = (not scenario.deterministic
                   and noise_uniform(seed, "missing", step, pick)
                   < scenario.missing_prob)
        if missing:
            n_missing += 1
        elif scenario.delay_steps <= 0:
            apply_feedback(pick, solved)
        else:
            pending.append((step + scenario.delay_steps, pick, solved))

    # Delayed quiz: one question per topic after the retention
    # delay. Missing quiz outcomes are excluded, never failures.
    retention = 2.0 ** (-scenario.quiz_delay_days
                        / scenario.forgetting_half_life_days)
    quiz_observed = 0
    quiz_correct = 0
    quiz_missing = 0
    for t in range(n):
        if (not scenario.deterministic
                and noise_uniform(seed, "quiz_missing", 0, t)
                < scenario.missing_prob):
            quiz_missing += 1
            continue
        prob = solve_probability(scenario, t,
                                 true_mastery[t] * retention)
        if scenario.deterministic:
            correct = prob >= 0.5
        else:
            correct = noise_uniform(seed, "quiz", 0, t) < prob
        quiz_observed += 1
        quiz_correct += int(correct)

    return {
        "scenario": scenario.name,
        "policy": policy,
        "seed": seed,
        "simulated": True,
        "picks": picks,
        "regret": regret,
        "initial_mastery": initial,
        "final_true_mastery": list(true_mastery),
        "final_modeled_mastery": list(modeled),
        "n_missing_outcomes": n_missing,
        "missing_rate": n_missing / scenario.horizon,
        "n_feedback_applied": n_applied,
        "quiz_accuracy": (quiz_correct / quiz_observed
                          if quiz_observed else None),
        "quiz_expected_accuracy": expected_quiz_accuracy(
            scenario, true_mastery),
        "quiz_n_observed": quiz_observed,
        "quiz_n_missing": quiz_missing,
    }


def _mean(values) -> float:
    return sum(values) / len(values) if values else 0.0


def _stdev(values) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def compare_policies(scenario: Scenario, seeds,
                     policies=POLICY_NAMES) -> dict:
    """Compare policies over seeded worlds of one scenario.

    Each seed is one world; every policy runs that world with
    common random numbers, so differences are paired by seed.
    Rows report mean and spread of pseudo-regret, delayed quiz
    accuracy over observed quiz outcomes, and the missing rate.
    ``oracle_identified_fraction`` is the share of worlds where
    the oracle is the unique lowest-regret policy."""
    seeds = list(seeds)
    per_policy = {name: [run_world(scenario, name, seed)
                         for seed in seeds]
                  for name in policies}
    rows = []
    for name in policies:
        worlds = per_policy[name]
        regrets = [w["regret"] for w in worlds]
        accuracies = [w["quiz_accuracy"] for w in worlds
                      if w["quiz_accuracy"] is not None]
        rows.append({
            "policy": name,
            "n_worlds": len(worlds),
            "regret_mean": _mean(regrets),
            "regret_sd": _stdev(regrets),
            "regret_max": max(regrets) if regrets else 0.0,
            "quiz_accuracy_mean": _mean(accuracies),
            "quiz_accuracy_sd": _stdev(accuracies),
            "quiz_expected_accuracy_mean": _mean(
                [w["quiz_expected_accuracy"] for w in worlds]),
            "missing_rate_mean": _mean(
                [w["missing_rate"] for w in worlds]),
        })
    best = min(rows, key=lambda row: row["regret_mean"])["policy"]
    identified = 0
    if "oracle" in per_policy:
        for i in range(len(seeds)):
            oracle_regret = per_policy["oracle"][i]["regret"]
            others = [per_policy[name][i]["regret"]
                      for name in policies if name != "oracle"]
            if all(oracle_regret < other for other in others):
                identified += 1
    return {
        "scenario": scenario.name,
        "simulated": True,
        "n_worlds_per_policy": len(seeds),
        "seeds": seeds,
        "rows": rows,
        "best_policy_by_regret": best,
        "oracle_identified_fraction": (identified / len(seeds)
                                       if seeds else 0.0),
        "simulation_note": SIMULATION_NOTE,
    }


def run_study(seeds=range(20)) -> dict:
    """The full predeclared study: well-specified, four
    misspecified students, and the deterministic-oracle limiting
    case, each over the same seeded worlds per policy."""
    seeds = list(seeds)
    return {
        "simulated": True,
        "n_worlds_per_policy": len(seeds),
        "scenarios": [compare_policies(scenario, seeds)
                      for scenario in study_scenarios()],
        "simulation_note": SIMULATION_NOTE,
    }


def main() -> None:
    report = run_study()
    print("Delayed-learning bandit simulator "
          f"({report['n_worlds_per_policy']} seeded worlds per policy)")
    print(report["simulation_note"])
    for entry in report["scenarios"]:
        print(f"\n{entry['scenario']} (simulation): "
              f"best by regret {entry['best_policy_by_regret']}, "
              "oracle identified in "
              f"{entry['oracle_identified_fraction']:.0%} of worlds")
        for row in entry["rows"]:
            print(f"  {row['policy']:<16} regret "
                  f"{row['regret_mean']:.4f} +- {row['regret_sd']:.4f}  "
                  f"delayed quiz accuracy (simulation) "
                  f"{row['quiz_accuracy_mean']:.4f}  "
                  f"missing rate {row['missing_rate_mean']:.3f}")


if __name__ == "__main__":
    main()
