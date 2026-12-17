"""Decision quality guardrails: diversity, starvation, calibration.

A policy can raise a proxy metric by repeatedly selecting easy or
high-frequency tags while neglecting rare topics, difficult
questions, or actual transfer. This module measures that failure
mode directly, with metrics and diagnostic flags that were
pre-registered in the GB21 issue before any result here was
measured:

- distinct topics attempted and topic coverage of the bank universe
- maximum days without practice by topic over the sequence window,
  counting the gaps before the first practice and after the last
  practice inside the window; a topic never practiced reports the
  full window
- fraction of eligible Hard exposure (Hard picks over steps where
  a Hard problem was eligible) and fraction of eligible rare-topic
  exposure (picks touching a rare topic over steps where one was
  eligible); a rare topic is carried by at most 5 bank problems
- repeated problem-family rate over picks after the first
- acceptance and completion rates where recorded
- model calibration by strata (difficulty, and rare-topic versus
  common-topic picks) where solve predictions are recorded

Where a field was never recorded, the metric reports not_measured
instead of a fabricated denominator or a zero dressed as a
measurement. Observed metrics require real logs: with no real log
supplied, ``observed_guardrails`` returns not_measured, and
scripted or demo history is never presented as observed. Seeded
trajectories are labeled simulated everywhere they appear, and
simulated guardrail numbers are never observed user outcomes. The
simulator has no refusal model, so acceptance and completion stay
not_measured even in simulation.

The flags are diagnostics that name a pattern, not an adoption
gate and not a live behavior change. A constrained-exploration
variant (a starvation ceiling inside simulation only) is run only
when the baseline diagnostics identify a problem, preserving
meaningful randomness through an epsilon escape and carrying its
own policy version label. Nothing here activates by default:
production selection, mastery, and rewards are untouched, and any
performance trade-off a constraint creates is reported next to the
coverage gain.

Run the study with ``python -m grindbandit.research.guardrails``.
"""

from __future__ import annotations

import copy
import random
import statistics
from collections import Counter

from grindbandit import mastery, problems
from grindbandit.cli import select_candidates
from grindbandit.policies import registry as reg
from grindbandit.policies import time_aware as ta
from grindbandit.research import policy_comparison as pc

GUARDRAIL_VERSION = "guardrails-v1"
CONSTRAINED_POLICY_VERSION = "guardrail-constrained-v1 (simulation only)"

# Pre-registered definitions and diagnostic thresholds (GB21 issue,
# fixed before any GB21 result was measured).
RARE_TOPIC_MAX_BANK_COUNT = 5
COVERAGE_FLAG_FRACTION = 0.5
STARVATION_FLAG_DAYS = 14.0
EXPOSURE_FLAG_FRACTION = 0.05
REPETITION_FLAG_RATE = 0.5
CALIBRATION_FLAG_GAP = 0.15
ACCEPTANCE_FLAG_RATE = 0.5
FLAG_MIN_PICKS = 20
FLAG_MIN_STRATUM = 20

# Constrained variant, simulation only: when a topic has gone at
# least this many days without practice, picks are restricted to
# eligible problems touching a stale topic, except that an epsilon
# share of steps ignores the restriction so exploration stays
# meaningfully random.
STARVATION_CEILING_DAYS = 10.0
CONSTRAINED_EPSILON = 0.2

SIMULATION_NOTE = (
    "Every trajectory here is simulated and labeled simulated. "
    "Simulated guardrail numbers are never observed user "
    "outcomes, and no policy is promoted on a simulation result."
)

_SECONDS_PER_DAY = 86400.0


def rare_topics(bank: list[dict]) -> set:
    """Topics carried by at most RARE_TOPIC_MAX_BANK_COUNT bank
    problems, the pre-registered rare-topic definition."""
    counts = Counter(t for p in bank for t in p["topics"])
    return {t for t, n in counts.items()
            if n <= RARE_TOPIC_MAX_BANK_COUNT}


def _calibration_rows(events: list[dict], key_fn) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for event in events:
        if event.get("predicted_prob") is None \
                or event.get("solved") is None:
            continue
        groups.setdefault(key_fn(event), []).append(event)
    rows = []
    for stratum in sorted(groups):
        group = groups[stratum]
        mean_predicted = sum(e["predicted_prob"] for e in group) / len(group)
        observed = sum(1 for e in group if e["solved"]) / len(group)
        rows.append({
            "stratum": stratum,
            "n": len(group),
            "mean_predicted": mean_predicted,
            "observed_rate": observed,
            "abs_gap": abs(mean_predicted - observed),
        })
    return rows


def sequence_metrics(events: list[dict], topic_universe, rare: set,
                     window_start_day: float, window_end_day: float,
                     source: str) -> dict:
    """Pre-registered guardrail metrics over one sequence.

    Each event is a pick with day, topics, difficulty, and family,
    plus optional eligible_hard, eligible_rare, accepted,
    completed, predicted_prob, and solved fields. A metric whose
    fields were never recorded is None and named in not_measured.
    ``source`` is "observed" for real logs and "simulated" for
    seeded trajectories, and it travels with every number.
    """
    events = sorted(events, key=lambda e: e["day"])
    universe = sorted(topic_universe)
    n_picks = len(events)
    attempted = {t for e in events for t in e["topics"]}

    gaps: dict[str, float] = {}
    for topic in universe:
        days = [e["day"] for e in events if topic in e["topics"]]
        if not days:
            gaps[topic] = window_end_day - window_start_day
            continue
        points = [window_start_day, *days, window_end_day]
        gaps[topic] = max(b - a for a, b in zip(points, points[1:]))
    starved = sorted(t for t in universe
                     if gaps[t] > STARVATION_FLAG_DAYS)

    def exposure(eligible_key: str, picked_fn):
        steps = [e for e in events if e.get(eligible_key) is not None]
        if not steps:
            return None, 0
        eligible_steps = [e for e in steps if e[eligible_key]]
        if not eligible_steps:
            return None, 0
        picked = sum(1 for e in eligible_steps if picked_fn(e))
        return picked / len(eligible_steps), len(eligible_steps)

    hard_fraction, hard_steps = exposure(
        "eligible_hard", lambda e: e["difficulty"] == "Hard")
    rare_fraction, rare_steps = exposure(
        "eligible_rare",
        lambda e: bool(set(e["topics"]) & rare))

    families = [e.get("family") for e in events]
    if n_picks > 1 and all(f is not None for f in families):
        seen: set = set()
        repeats = 0
        for family in families:
            if family in seen:
                repeats += 1
            seen.add(family)
        repeat_rate = repeats / (n_picks - 1)
    elif n_picks <= 1:
        repeat_rate = 0.0
    else:
        repeat_rate = None

    def rate(key: str):
        recorded = [e[key] for e in events if e.get(key) is not None]
        if not recorded:
            return None, 0
        return sum(1 for v in recorded if v) / len(recorded), len(recorded)

    acceptance_rate, n_offers = rate("accepted")
    completion_rate, _ = rate("completed")

    calibration_by_difficulty = _calibration_rows(
        events, lambda e: e["difficulty"])
    calibration_by_rarity = _calibration_rows(
        events,
        lambda e: "rare_topic" if set(e["topics"]) & rare
        else "common_topic")
    if not calibration_by_difficulty:
        calibration_by_difficulty = None
        calibration_by_rarity = None

    not_measured = []
    if hard_fraction is None:
        not_measured.append("eligible_hard_exposure_fraction")
    if rare_fraction is None:
        not_measured.append("eligible_rare_exposure_fraction")
    if repeat_rate is None:
        not_measured.append("repeated_problem_family_rate")
    if acceptance_rate is None:
        not_measured.append("acceptance_rate")
    if completion_rate is None:
        not_measured.append("completion_rate")
    if calibration_by_difficulty is None:
        not_measured.append("calibration")

    coverage = (len(attempted & set(universe)) / len(universe)
                if universe else 0.0)
    window_days = window_end_day - window_start_day
    flags: list[dict] = []

    def flag(name: str, detail: str) -> None:
        flags.append({"flag": name, "detail": detail})

    if n_picks >= FLAG_MIN_PICKS and coverage < COVERAGE_FLAG_FRACTION:
        flag("coverage",
             f"distinct topics {len(attempted & set(universe))} of "
             f"{len(universe)} ({coverage:.2f} coverage) over "
             f"{n_picks} picks")
    if window_days >= STARVATION_FLAG_DAYS and starved:
        flag("starvation",
             f"topics over {STARVATION_FLAG_DAYS:g} days without "
             f"practice: {', '.join(starved)}")
    if hard_fraction is not None and hard_steps >= FLAG_MIN_PICKS \
            and hard_fraction < EXPOSURE_FLAG_FRACTION:
        flag("hard_exposure",
             f"eligible Hard exposure {hard_fraction:.3f} over "
             f"{hard_steps} steps with Hard eligible")
    if rare_fraction is not None and rare_steps >= FLAG_MIN_PICKS \
            and rare_fraction < EXPOSURE_FLAG_FRACTION:
        flag("rare_exposure",
             f"eligible rare-topic exposure {rare_fraction:.3f} "
             f"over {rare_steps} steps with a rare topic eligible")
    if repeat_rate is not None and n_picks >= FLAG_MIN_PICKS \
            and repeat_rate > REPETITION_FLAG_RATE:
        flag("repetition",
             f"repeated problem-family rate {repeat_rate:.3f} over "
             f"{n_picks} picks")
    for rows in (calibration_by_difficulty or [],
                 calibration_by_rarity or []):
        for row in rows:
            if row["n"] >= FLAG_MIN_STRATUM \
                    and row["abs_gap"] > CALIBRATION_FLAG_GAP:
                flag("calibration",
                     f"stratum {row['stratum']}: mean predicted "
                     f"{row['mean_predicted']:.3f} against observed "
                     f"{row['observed_rate']:.3f} over {row['n']} "
                     f"outcomes")
    if acceptance_rate is not None and n_offers >= FLAG_MIN_PICKS \
            and acceptance_rate < ACCEPTANCE_FLAG_RATE:
        flag("acceptance",
             f"acceptance rate {acceptance_rate:.3f} over "
             f"{n_offers} recorded offers")

    return {
        "source": source,
        "guardrail_version": GUARDRAIL_VERSION,
        "n_picks": n_picks,
        "window_days": window_days,
        "distinct_topics_attempted": len(attempted & set(universe)),
        "topic_universe_size": len(universe),
        "topic_coverage_fraction": coverage,
        "max_days_without_practice_by_topic": gaps,
        "max_days_without_practice": max(gaps.values()) if gaps else 0.0,
        "starved_topics": starved,
        "eligible_hard_exposure_fraction": hard_fraction,
        "eligible_hard_steps": hard_steps,
        "eligible_rare_exposure_fraction": rare_fraction,
        "eligible_rare_steps": rare_steps,
        "repeated_problem_family_rate": repeat_rate,
        "acceptance_rate": acceptance_rate,
        "completion_rate": completion_rate,
        "calibration_by_difficulty": calibration_by_difficulty,
        "calibration_by_rarity": calibration_by_rarity,
        "not_measured": not_measured,
        "flags": flags,
    }


def observed_guardrails(state: dict, bank: list[dict]) -> dict:
    """Guardrails over a real attempt log.

    Observed metrics require real logs. An empty log is
    not_measured, never a zero. Fields the log does not record
    (solve predictions, completion) stay not_measured; eligibility
    exposure and acceptance are measured only where a logged
    attempt links to a recommendation record carrying them.
    """
    log = [e for e in state.get("log") or []
           if e.get("ts") is not None and e.get("topics")]
    if not log:
        return {
            "source": "observed",
            "status": "not_measured",
            "guardrail_version": GUARDRAIL_VERSION,
            "reason": "No real attempt log was supplied, so "
                      "observed guardrails are not measured. "
                      "Scripted or demo history is not observed "
                      "data.",
        }
    families = problems.load_families()
    rare = rare_topics(bank)
    by_id = {p["id"]: p for p in bank}
    recs = {r.get("id"): r for r in state.get("recommendations") or []}
    start = min(e["ts"] for e in log)
    events = []
    for entry in log:
        event = {
            "day": (entry["ts"] - start) / _SECONDS_PER_DAY,
            "topics": list(entry["topics"]),
            "difficulty": entry.get("difficulty"),
            "family": problems.primary_family(
                entry.get("problem_id"), families),
            "solved": entry.get("solved"),
        }
        status = entry.get("recommendation_status") or {}
        if "accepted" in status:
            event["accepted"] = bool(status["accepted"])
        if entry.get("completed") is not None:
            event["completed"] = bool(entry["completed"])
        rec = recs.get(entry.get("recommendation_id"))
        eligibility = ((rec or {}).get("policy") or {}).get("eligibility")
        if eligibility:
            eligible = [by_id[e["problem_id"]] for e in eligibility
                        if e.get("eligible")
                        and e.get("problem_id") in by_id]
            event["eligible_hard"] = any(
                p["difficulty"] == "Hard" for p in eligible)
            event["eligible_rare"] = any(
                set(p["topics"]) & rare for p in eligible)
        events.append(event)
    window_end = max(e["day"] for e in events)
    report = sequence_metrics(
        events, problems.all_topics(bank), rare,
        window_start_day=0.0, window_end_day=window_end,
        source="observed")
    report["status"] = "measured"
    return report


def simulate_trajectory(policy_name: str, seed: int, days: int = 28,
                        budget_minutes: float = 60.0,
                        samples: int = 500,
                        constrained: bool = False) -> dict:
    """One seeded simulated trajectory under one policy.

    The world is the policy-comparison simulated world (scripted
    starting history, known true mastery, match-gated learning),
    run one session per day so starvation over days is visible.
    Every number is simulated. The model prediction recorded per
    pick is the modeled-mastery solve probability, scored against
    the simulated outcome for calibration by strata. Acceptance
    and completion are not recorded: the simulator has no refusal
    model, so they stay not_measured.

    With ``constrained=True`` the starvation-ceiling variant runs
    instead: stale topics restrict the candidate set, with an
    epsilon escape preserving meaningful randomness. It carries
    its own policy version label and exists in simulation only.
    """
    if policy_name not in reg.POLICY_NAMES:
        raise ValueError(f"unknown policy {policy_name!r}")
    bank, state, learner, now = pc.build_world(seed)
    state = copy.deepcopy(state)
    learner = copy.deepcopy(learner)
    quiz = pc.quiz_set(bank, state)
    families = problems.load_families()
    rare = rare_topics(bank)
    rng = random.Random(seed + 4242)
    dur_rng = random.Random(seed + 999)
    durations = {p["id"]: pc.true_duration_minutes(dur_rng, p["difficulty"])
                 for p in bank}
    last_practiced: dict[str, float] = {}
    for entry in state.get("log") or []:
        day = (entry["ts"] - now) / _SECONDS_PER_DAY
        for topic in entry["topics"]:
            last_practiced[topic] = max(
                day, last_practiced.get(topic, day))
    events: list[dict] = []
    picks: list[int] = []
    n_solved = 0
    step = 0
    for day in range(days):
        day_now = now + day * _SECONDS_PER_DAY
        spent = 0.0
        while spent < budget_minutes:
            candidates, _ = select_candidates(bank, state, day_now)
            if not candidates:
                break
            eligible_hard = any(p["difficulty"] == "Hard"
                                for p in candidates)
            eligible_rare = any(set(p["topics"]) & rare
                                for p in candidates)
            pool = candidates
            if constrained:
                stale = {t for t in problems.all_topics(bank)
                         if day - last_practiced.get(t, -float(days))
                         >= STARVATION_CEILING_DAYS}
                restricted = [p for p in candidates
                              if set(p["topics"]) & stale]
                if restricted and rng.random() >= CONSTRAINED_EPSILON:
                    pool = restricted
            picked = ta.pick(policy_name, pool, state, day_now,
                             budget_minutes - spent,
                             seed=seed + step, samples=samples)
            if picked is None:
                break
            true_min = durations[picked["id"]]
            spent += true_min
            modeled = sum(mastery.mean(state, t, day_now)
                          for t in picked["topics"]) / len(picked["topics"])
            true_mean = sum(learner["mastery"][t]
                            for t in picked["topics"]) / len(picked["topics"])
            solved = rng.random() < pc.solve_probability(
                true_mean, picked["difficulty"])
            events.append({
                "day": float(day),
                "topics": list(picked["topics"]),
                "difficulty": picked["difficulty"],
                "family": problems.primary_family(picked["id"], families),
                "eligible_hard": eligible_hard,
                "eligible_rare": eligible_rare,
                "predicted_prob": pc.solve_probability(
                    modeled, picked["difficulty"]),
                "solved": solved,
            })
            if solved:
                n_solved += 1
            pc._log_attempt(state, picked, solved, int(round(true_min)),
                            day_now,
                            attempt_id=f"att-sim-gb21-{seed}-{step}")
            pc.apply_learning(learner, picked, solved)
            for topic in picked["topics"]:
                last_practiced[topic] = float(day)
            picks.append(picked["id"])
            step += 1
    report = sequence_metrics(
        events, problems.all_topics(bank), rare,
        window_start_day=0.0, window_end_day=float(days),
        source="simulated")
    picked_set = set(picks)
    scored_quiz = [q for q in quiz if q["id"] not in picked_set]
    report.update({
        "policy": policy_name,
        "policy_version": (CONSTRAINED_POLICY_VERSION if constrained
                           else reg.POLICY_VERSION),
        "constrained": constrained,
        "seed": seed,
        "days": days,
        "budget_minutes": float(budget_minutes),
        "solve_rate": (n_solved / len(picks)) if picks else 0.0,
        "transfer_proxy": pc.transfer_proxy(learner, scored_quiz),
        "simulation_note": SIMULATION_NOTE,
    })
    return report


def _mean(values) -> float:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else 0.0


def _aggregate(policy_name: str, trajectories: list[dict]) -> dict:
    flag_counts = Counter(flag["flag"] for t in trajectories
                          for flag in t["flags"])
    calibration_gaps = [
        row["abs_gap"] for t in trajectories
        for row in (t["calibration_by_difficulty"] or [])]
    return {
        "policy": policy_name,
        "source": "simulated",
        "policy_version": trajectories[0]["policy_version"],
        "n_trajectories": len(trajectories),
        "n_picks_mean": _mean([t["n_picks"] for t in trajectories]),
        "distinct_topics_mean": _mean(
            [t["distinct_topics_attempted"] for t in trajectories]),
        "topic_coverage_mean": _mean(
            [t["topic_coverage_fraction"] for t in trajectories]),
        "max_days_without_practice_mean": _mean(
            [t["max_days_without_practice"] for t in trajectories]),
        "eligible_hard_exposure_mean": _mean(
            [t["eligible_hard_exposure_fraction"] for t in trajectories]),
        "eligible_rare_exposure_mean": _mean(
            [t["eligible_rare_exposure_fraction"] for t in trajectories]),
        "repeated_problem_family_rate_mean": _mean(
            [t["repeated_problem_family_rate"] for t in trajectories]),
        "calibration_abs_gap_mean": _mean(calibration_gaps),
        "solve_rate_mean": _mean([t["solve_rate"] for t in trajectories]),
        "transfer_proxy_mean": _mean(
            [t["transfer_proxy"] for t in trajectories]),
        "transfer_proxy_sd": (
            statistics.stdev([t["transfer_proxy"] for t in trajectories])
            if len(trajectories) > 1 else 0.0),
        "flags": dict(sorted(flag_counts.items())),
    }


def run_study(seeds=range(20), days: int = 28,
              budget_minutes: float = 60.0, samples: int = 500) -> dict:
    """Guardrails for every registered policy on seeded simulated
    trajectories, plus the constrained experiment when warranted.

    The constrained variant runs only if the baseline diagnostics
    identify a problem: a flag firing in at least half the
    trajectories of any policy. It is compared against the
    production policy on the same seeds, and its transfer
    trade-off is a named field next to the coverage change.
    Observed guardrails are not_measured: no real log is part of
    this study.
    """
    seeds = list(seeds)
    rows = []
    baseline: dict[str, list[dict]] = {}
    for name in reg.POLICY_NAMES:
        trajectories = [
            simulate_trajectory(name, seed, days=days,
                                budget_minutes=budget_minutes,
                                samples=samples)
            for seed in seeds]
        baseline[name] = trajectories
        rows.append(_aggregate(name, trajectories))
    warranted = any(
        count >= (len(seeds) + 1) // 2
        for row in rows for count in row["flags"].values())
    experiment: dict = {
        "warranted": bool(warranted),
        "reason": (
            "Baseline diagnostics flagged a coverage, starvation, "
            "exposure, repetition, or calibration pattern in at "
            "least half the trajectories of a policy, so the "
            "starvation-ceiling variant was run in simulation."
            if warranted else
            "No baseline flag fired in at least half the "
            "trajectories of any policy, so no constrained variant "
            "was run."),
    }
    if warranted:
        production = reg.active_production_policy()
        constrained = [
            simulate_trajectory(production, seed, days=days,
                                budget_minutes=budget_minutes,
                                samples=samples, constrained=True)
            for seed in seeds]
        constrained_row = _aggregate(production, constrained)
        base_row = next(r for r in rows if r["policy"] == production)
        experiment.update({
            "policy": production,
            "policy_version": CONSTRAINED_POLICY_VERSION,
            "starvation_ceiling_days": STARVATION_CEILING_DAYS,
            "epsilon": CONSTRAINED_EPSILON,
            "baseline": base_row,
            "constrained": constrained_row,
            "transfer_tradeoff": (
                constrained_row["transfer_proxy_mean"]
                - base_row["transfer_proxy_mean"]),
            "coverage_change": (
                constrained_row["topic_coverage_mean"]
                - base_row["topic_coverage_mean"]),
            "max_gap_change_days": (
                constrained_row["max_days_without_practice_mean"]
                - base_row["max_days_without_practice_mean"]),
        })
    return {
        "source": "simulated",
        "guardrail_version": GUARDRAIL_VERSION,
        "policy_version": reg.POLICY_VERSION,
        "days": days,
        "budget_minutes": float(budget_minutes),
        "seeds": seeds,
        "rows": rows,
        "constrained_experiment": experiment,
        "observed": observed_guardrails(
            {"log": [], "recommendations": []}, problems.load()),
        "simulation_note": SIMULATION_NOTE,
    }


def main() -> None:
    report = run_study()
    print("Decision quality guardrails "
          f"({len(report['seeds'])} seeded simulated trajectories "
          f"per policy, {report['days']} days)")
    print(report["simulation_note"])
    print(f"Observed guardrails: {report['observed']['status']} "
          "(no real log supplied)")
    for row in report["rows"]:
        print(
            f"  {row['policy']:<18} simulated coverage "
            f"{row['topic_coverage_mean']:.3f}  max gap "
            f"{row['max_days_without_practice_mean']:.1f}d  Hard "
            f"exposure {row['eligible_hard_exposure_mean']:.3f}  "
            f"rare exposure {row['eligible_rare_exposure_mean']:.3f}  "
            f"repeat family "
            f"{row['repeated_problem_family_rate_mean']:.3f}  "
            f"calibration gap {row['calibration_abs_gap_mean']:.3f}  "
            f"transfer {row['transfer_proxy_mean']:.4f}  "
            f"flags {row['flags']}")
    experiment = report["constrained_experiment"]
    print(f"Constrained experiment warranted: "
          f"{experiment['warranted']}")
    if experiment["warranted"]:
        print(
            f"  simulated transfer trade-off "
            f"{experiment['transfer_tradeoff']:+.4f}, coverage "
            f"change {experiment['coverage_change']:+.3f}, max gap "
            f"change {experiment['max_gap_change_days']:+.1f} days "
            f"({experiment['policy_version']})")


if __name__ == "__main__":
    main()
