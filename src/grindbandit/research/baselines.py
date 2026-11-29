"""Predeclared simpler-policy baselines for the GB18 complexity gate.

A contextual bandit is not automatically preferable to a well-tuned
noncontextual or spaced scheduler, so LinTS is challenged here by
five equally constrained baselines, all drawing from the same
eligible set under the live eligibility rule:

- ``uniform``: seeded uniform choice among the eligible candidates.
- ``least_recent``: the candidate whose weakest topic went longest
  without practice (never-practiced counts as the full 30-day cap,
  the same staleness rule live selection uses).
- ``lowest_mastery``: the candidate whose weakest topic has the
  lowest modeled mastery. This is the same rule the GB17
  weakest-topic challenger uses, restated here as the predeclared
  simplest baseline.
- ``spaced_repetition``: a fixed interval ladder, 1, 3, 7, 14, then
  30 days by consecutive solves on the problem. A review is due
  once the age since its last attempt reaches its rung; the most
  overdue due review wins, and with no review due the policy falls
  back to least-recently-practiced. The ladder is fixed before any
  result is looked at: it is a starting schedule, not a fitted
  optimum, and no retention measurement has been fitted to it.
- ``noncontextual_ts``: Thompson sampling with no context features.
  One Beta per topic, updated from logged solve outcomes only, with
  a (1, 1) prior on unseen topics. A candidate is scored by the
  sampled rate of its weakest topic (weakest by modeled mastery),
  so the policy learns which topics pay off without ever seeing a
  context vector.

Every picker is a pure function of (candidates, state, now, seed):
picking never mutates the state, never touches mastery, the bandit
posterior, or rewards, and never writes. Ties always go to the
lowest problem id, so every pick is reproducible from its seed.
Nothing here runs in live selection: these are shadow challengers
for the offline GB5 scenario comparison, and LinTS stays the only
production policy until real measurement passes the gate.
"""

from __future__ import annotations

import random

from grindbandit import bandit, mastery
from grindbandit.policies import time_aware as ta

BASELINE_NAMES = ["uniform", "least_recent", "lowest_mastery",
                  "spaced_repetition", "noncontextual_ts"]

# Fixed spaced-repetition ladder, in days, by consecutive solves on
# the problem: rung 0 after one solve, rung 1 after two, and so on,
# capped at the 30-day rung. Predeclared, not fitted.
SPACED_INTERVALS_DAYS = (1.0, 3.0, 7.0, 14.0, 30.0)

_SECONDS_PER_DAY = 86400.0


def _ordered(candidates: list[dict]) -> list[dict]:
    return sorted(candidates, key=lambda p: p["id"])


def _weakest_mastery(problem: dict, state: dict, now: float) -> float:
    """Modeled mastery of the problem's weakest topic."""
    tm = {t: mastery.mean(state, t, now) for t in problem["topics"]}
    return tm[bandit.weakest_topic(problem, tm)]


def _pick_uniform(candidates, state, now, seed):
    rng = random.Random(seed)
    return rng.choice(_ordered(candidates))


def _pick_least_recent(candidates, state, now, seed):
    return min(_ordered(candidates),
               key=lambda p: (-ta.interval_days(p, state, now), p["id"]))


def _pick_lowest_mastery(candidates, state, now, seed):
    return min(_ordered(candidates),
               key=lambda p: (_weakest_mastery(p, state, now), p["id"]))


def consecutive_solves(problem_id: int, log: list[dict]) -> int:
    """Consecutive solves on one problem, most recent first.

    Walks the log backwards over that problem's attempts and counts
    solves until the first failure. A failure resets the streak, so
    a solve-fail-solve history sits on rung 1, not rung 3.
    """
    streak = 0
    for entry in reversed(log or []):
        if entry.get("problem_id") != problem_id:
            continue
        if entry.get("solved"):
            streak += 1
        else:
            break
    return streak


def _review_state(problem: dict, state: dict, now: float):
    """(due, overdue_days) for one problem under the fixed ladder.

    Returns None when the problem is not a review at all: never
    solved, or no record of its last attempt. A due review carries
    its overdue days; a not-yet-due review carries a negative value.
    """
    record = (state.get("problems") or {}).get(str(problem["id"]), {})
    if not record.get("ever_solved"):
        return None
    last = record.get("last_ts")
    if last is None:
        return None
    rung = min(consecutive_solves(problem["id"], state.get("log") or []),
               len(SPACED_INTERVALS_DAYS) - 1)
    interval = SPACED_INTERVALS_DAYS[rung]
    age_days = (now - last) / _SECONDS_PER_DAY
    return age_days >= interval, age_days - interval


def _pick_spaced_repetition(candidates, state, now, seed):
    due = []
    for p in _ordered(candidates):
        review = _review_state(p, state, now)
        if review is not None and review[0]:
            due.append((-review[1], p["id"], p))
    if due:
        return min(due)[2]
    return _pick_least_recent(candidates, state, now, seed)


def _topic_beta_counts(state: dict) -> dict[str, list[float]]:
    """Per-topic Beta counts from logged solve outcomes only.

    Every topic on an attempted problem gains one success on a
    solve and one failure otherwise, starting from the (1, 1)
    prior. No context feature is read anywhere in this path.
    """
    counts: dict[str, list[float]] = {}
    for entry in state.get("log") or []:
        for topic in entry.get("topics") or []:
            alpha, beta = counts.setdefault(topic, [1.0, 1.0])
            if entry.get("solved"):
                counts[topic][0] = alpha + 1.0
            else:
                counts[topic][1] = beta + 1.0
    return counts


def _pick_noncontextual_ts(candidates, state, now, seed):
    rng = random.Random(seed)
    counts = _topic_beta_counts(state)
    topics = sorted({t for p in candidates for t in p["topics"]})
    sampled = {t: rng.betavariate(*counts.get(t, [1.0, 1.0]))
               for t in topics}
    best = None
    best_key = None
    for p in _ordered(candidates):
        tm = {t: mastery.mean(state, t, now) for t in p["topics"]}
        weak = bandit.weakest_topic(p, tm)
        key = (-sampled[weak], p["id"])
        if best_key is None or key < best_key:
            best_key = key
            best = p
    return best


_PICKERS = {
    "uniform": _pick_uniform,
    "least_recent": _pick_least_recent,
    "lowest_mastery": _pick_lowest_mastery,
    "spaced_repetition": _pick_spaced_repetition,
    "noncontextual_ts": _pick_noncontextual_ts,
}


def pick(baseline_name: str, candidates: list[dict], state: dict,
         now: float, budget_minutes: float, seed: int,
         samples: int | None = None) -> dict | None:
    """One pick under a named baseline, from the given candidates.

    All baselines draw from the same candidate list, so comparisons
    are eligibility-matched by construction. ``budget_minutes`` is
    the remaining budget at this step: the baselines do not price
    duration, so they ignore it, and the comparison holds the
    budget fixed across policies instead. ``samples`` is accepted
    for dispatcher compatibility with the LinTS picker and ignored:
    no baseline runs a Monte Carlo estimate. Returns None when
    there is nothing to pick. Raises ValueError on an unknown name
    instead of silently falling back to a default.
    """
    if baseline_name not in _PICKERS:
        raise ValueError(f"unknown baseline: {baseline_name!r}")
    if not candidates:
        return None
    return _PICKERS[baseline_name](candidates, state, now, seed)
