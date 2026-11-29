"""GB18 comparison: simpler-policy challengers against present LinTS.

The GB5 scenario laboratory (``grindbandit.research.policy_comparison``)
supplies the simulated world: a scripted 30-attempt history over 13
days logged through the real engine, a true learner with known
mastery, true durations fixed per replication across policies, and a
novel quiz set fixed before any session runs. This module adds the
GB18 comparison on top of it: the five predeclared baselines from
``grindbandit.research.baselines`` plus the present LinTS, run through
fixed 15, 30, and 60 minute sessions over at least 20 seeded worlds.

Identical conditions, by construction and checked in the tests: every
policy in one replication starts from the same world, the same quiz
set, the same true durations, the same eligible set under the live
eligibility rule, and the same attempt budget. A quiz problem a policy
practiced during its session stops being a transfer test for that
policy, which is the novelty rule, not a difference in conditions.

Outcomes are paired by replication: delayed retention is the transfer
proxy (mean solve probability over the novel quiz set after the
session), and the solve outcome is the session solve rate. Both are
reported with paired bootstrap 95 percent intervals against LinTS.

The complexity gate, predeclared: LinTS keeps its standing only when
its paired transfer advantage over the best simpler policy has an
interval entirely above zero at a majority of budgets. Otherwise the
verdict is RETAIN_SIMPLER, naming the best simpler policy: the
contextual bandit has no supported advantage over the simpler
scheduler, so the simpler policy is retained. A simpler policy whose
own interval sits entirely above zero is flagged as the simulation
challenger, subject to the same overrun and starvation gates GB17
uses. Either way the verdict is simulation-only: adoption needs real
measurement, and no causal lift is ever estimated from historical
nonrandom self-selection. On real data the verdict stays NOT
IDENTIFIABLE until 30 linked delayed-transfer observations exist.

Run as a script: ``python -m grindbandit.research.compare_policies``
prints the report as JSON.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from grindbandit.policies import time_aware as ta
from grindbandit.research import baselines
from grindbandit.research import policy_comparison as pc

# The comparison set: the present LinTS first as the reference, then
# the five predeclared simpler baselines.
COMPARED_POLICIES = ["lints"] + baselines.BASELINE_NAMES

# Default worlds per budget. The acceptance needs at least 20.
DEFAULT_REPLICATIONS = 20

REAL_DATA_NOTE = (
    "No causal policy lift is estimated from historical logs: past "
    "practice was nonrandom self-selection, so a comparison on that "
    "history could not separate the policy from the learner who chose "
    "it. The real-data verdict is NOT IDENTIFIABLE until 30 linked "
    "delayed-transfer observations exist, and only a prospective "
    "measurement can change it."
)

SIMULATION_NOTE = (
    "Simulation validates the comparison machinery only. A simulation "
    "winner is a win inside the simulated world, never evidence about "
    "real users, and never promotes a policy: adoption needs real "
    "measurement."
)


def dispatch(policy_name: str, candidates: list[dict], state: dict,
             now: float, budget_minutes: float, seed: int,
             samples: int = 1000) -> dict | None:
    """Route one pick to the right picker: a baseline to
    ``grindbandit.research.baselines``, LinTS to the production
    selector unchanged."""
    if policy_name in baselines.BASELINE_NAMES:
        return baselines.pick(policy_name, candidates, state, now,
                              budget_minutes, seed, samples)
    return ta.pick(policy_name, candidates, state, now, budget_minutes,
                   seed, samples)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _stdev(values: list[float]) -> float:
    import statistics

    return statistics.stdev(values) if len(values) > 1 else 0.0


def compare(budgets=pc.BUDGETS, replications: int = DEFAULT_REPLICATIONS,
            base_seed: int = 7, samples: int = 1000) -> dict:
    """Compare every policy at every budget over replications of the
    simulated world. Each replication builds one world and runs all
    six policies from identical starting conditions, so differences
    are paired by replication.

    The report carries one row per policy per budget, the per-budget
    complexity analysis, and the overall complexity verdict. The
    real-data verdict is NOT IDENTIFIABLE throughout: this
    comparison is machinery validation, and nothing in it changes
    what real measurement has or has not shown.
    """
    rows: list[dict] = []
    for budget in budgets:
        per_policy: dict[str, list[dict]] = {name: [] for name in COMPARED_POLICIES}
        for rep in range(replications):
            seed = base_seed + rep
            bank, state, learner, now = pc.build_world(seed)
            quiz = pc.quiz_set(bank, state)
            for name in COMPARED_POLICIES:
                per_policy[name].append(
                    pc.run_session(name, bank, state, learner, now, budget,
                                   seed=seed, samples=samples, quiz=quiz,
                                   pick_fn=dispatch))
        base = per_policy["lints"]
        base_transfer = [s["transfer_proxy"] for s in base]
        base_solve = [s["solve_rate"] for s in base]
        base_hard = _mean([s["hard_share"] for s in base])
        base_cov = _mean([s["topics_covered"] for s in base])
        for name in COMPARED_POLICIES:
            sessions = per_policy[name]
            transfers = [s["transfer_proxy"] for s in sessions]
            diffs = [a - b for a, b in zip(transfers, base_transfer)]
            ci_low, ci_high = pc._paired_bootstrap_ci(diffs, seed=base_seed)
            solves = [s["solve_rate"] for s in sessions]
            solve_diffs = [a - b for a, b in zip(solves, base_solve)]
            s_low, s_high = pc._paired_bootstrap_ci(solve_diffs,
                                                    seed=base_seed)
            overrun_mean = _mean([s["overrun_minutes"] for s in sessions])
            overrun_flag = overrun_mean > pc.OVERRUN_TOLERANCE_FRACTION * budget
            hard = _mean([s["hard_share"] for s in sessions])
            cov = _mean([s["topics_covered"] for s in sessions])
            starvation_flag = (
                (base_hard > 0.01 and hard < pc.STARVATION_FRACTION * base_hard)
                or (base_cov > 0 and cov < pc.COVERAGE_FRACTION * base_cov)
            )
            rows.append({
                "policy": name,
                "budget": budget,
                "transfer_proxy_mean": _mean(transfers),
                "transfer_proxy_sd": _stdev(transfers),
                "transfer_diff_vs_lints_mean": _mean(diffs),
                "transfer_diff_ci_low": ci_low,
                "transfer_diff_ci_high": ci_high,
                "solve_rate_mean": _mean(solves),
                "solve_rate_sd": _stdev(solves),
                "solve_diff_vs_lints_mean": _mean(solve_diffs),
                "solve_diff_ci_low": s_low,
                "solve_diff_ci_high": s_high,
                "spent_mean": _mean([s["spent_minutes"] for s in sessions]),
                "n_picks_mean": _mean([s["n_picks"] for s in sessions]),
                "overrun_mean": overrun_mean,
                "overrun_max": max(s["overrun_minutes"] for s in sessions),
                "overrun_flag": bool(overrun_flag),
                "hard_share": hard,
                "topics_covered_mean": cov,
                "starvation_flag": bool(starvation_flag),
                "n_quiz_mean": _mean([s["n_quiz"] for s in sessions]),
                "n_replications": replications,
            })
    verdict = complexity_verdict(rows, budgets=tuple(budgets))
    return {
        "module": "gb18-v1",
        "policy_version": "policy-v1",
        "policies": list(COMPARED_POLICIES),
        "budgets": list(budgets),
        "replications": replications,
        "base_seed": base_seed,
        "rows": rows,
        "per_budget": verdict["per_budget"],
        "complexity_verdict": verdict["verdict"],
        "best_simpler": verdict["best_simpler"],
        "simpler_challenger": verdict["simpler_challenger"],
        "complexity_reason": verdict["reason"],
        "simulation_note": SIMULATION_NOTE,
        "real_data_verdict": "NOT_IDENTIFIABLE",
        "real_data_note": REAL_DATA_NOTE,
    }


def complexity_verdict(rows: list[dict], budgets) -> dict:
    """The predeclared complexity gate over comparison rows.

    Per budget, the best simpler policy is the baseline with the
    largest mean transfer difference against LinTS. LinTS has a
    supported advantage at that budget when the best simpler
    policy's interval sits entirely below zero. LinTS keeps its
    standing only when that holds at a majority of budgets;
    otherwise the verdict is RETAIN_SIMPLER. A baseline whose own
    interval sits entirely above zero, with no overrun and no
    starvation, is flagged as the simulation challenger for that
    budget. Rows need only the policy, budget, transfer difference
    interval, and the two flags, so the gate can be checked on
    fabricated rows as well as on a full comparison.
    """
    per_budget: dict[int, dict] = {}
    supported_budgets = 0
    challenger: str | None = None
    challenger_diff = 0.0
    simpler_means: Counter = Counter()
    simpler_counts: Counter = Counter()
    for budget in budgets:
        budget_rows = {r["policy"]: r for r in rows
                       if r["budget"] == budget}
        if "lints" not in budget_rows:
            continue
        best_name: str | None = None
        best_row: dict | None = None
        for name in baselines.BASELINE_NAMES:
            row = budget_rows.get(name)
            if row is None:
                continue
            simpler_means[name] += row["transfer_diff_vs_lints_mean"]
            simpler_counts[name] += 1
            if (best_row is None
                    or row["transfer_diff_vs_lints_mean"]
                    > best_row["transfer_diff_vs_lints_mean"]):
                best_name, best_row = name, row
            if (row["transfer_diff_ci_low"] > 0.0
                    and not row["overrun_flag"]
                    and not row["starvation_flag"]
                    and row["transfer_diff_vs_lints_mean"] > challenger_diff):
                challenger = name
                challenger_diff = row["transfer_diff_vs_lints_mean"]
        if best_row is None:
            continue
        lints_supported = best_row["transfer_diff_ci_high"] < 0.0
        if lints_supported:
            supported_budgets += 1
        per_budget[budget] = {
            "best_simpler": best_name,
            "best_simpler_diff_mean":
                best_row["transfer_diff_vs_lints_mean"],
            "best_simpler_diff_ci_low": best_row["transfer_diff_ci_low"],
            "best_simpler_diff_ci_high": best_row["transfer_diff_ci_high"],
            "lints_advantage_supported": bool(lints_supported),
            "simpler_challenger": (
                challenger if challenger is not None else None),
        }
    best_simpler = None
    best_mean = None
    for name in baselines.BASELINE_NAMES:
        if simpler_counts[name] == 0:
            continue
        mean = simpler_means[name] / simpler_counts[name]
        if best_mean is None or mean > best_mean:
            best_mean = mean
            best_simpler = name
    majority = len(list(budgets)) // 2 + 1 if budgets else 0
    verdict = ("LINTS_SUPPORTED"
               if supported_budgets >= majority and budgets
               else "RETAIN_SIMPLER")
    if verdict == "LINTS_SUPPORTED":
        reason = (
            "LinTS beats the best simpler policy with a paired 95 "
            "percent interval entirely above zero at a majority of "
            "budgets, so the contextual bandit's complexity is "
            "supported in simulation. Adoption still needs real "
            "measurement.")
    else:
        reason = (
            "No supported advantage for LinTS over the best simpler "
            "policy: the paired interval for the best simpler policy "
            f"({best_simpler}) does not sit entirely below zero at a "
            "majority of budgets, so the simpler policy is retained "
            "and the contextual bandit is not promoted on this "
            "evidence. Simulation only; real measurement decides.")
    return {
        "verdict": verdict,
        "per_budget": per_budget,
        "best_simpler": best_simpler,
        "simpler_challenger": challenger,
        "reason": reason,
    }


def real_data_verdict(state: dict) -> dict:
    """The real-data gate on a state dict, read-only.

    Delegates the linked-observation count to the GB17 gate and
    adds the GB18 rule in writing: no causal lift is estimated
    from historical nonrandom self-selection, whatever the count.
    """
    verdict = pc.evaluate(state)
    verdict["note"] = REAL_DATA_NOTE
    return verdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare simpler-policy baselines against LinTS "
                    "in the GB5 simulator.")
    parser.add_argument("--replications", type=int,
                        default=DEFAULT_REPLICATIONS,
                        help="seeded simulator worlds per budget")
    parser.add_argument("--budgets", type=int, nargs="+",
                        default=list(pc.BUDGETS),
                        help="session budgets in minutes")
    parser.add_argument("--base-seed", type=int, default=7,
                        help="first world seed")
    args = parser.parse_args(argv)
    report = compare(budgets=tuple(args.budgets),
                     replications=args.replications,
                     base_seed=args.base_seed)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
