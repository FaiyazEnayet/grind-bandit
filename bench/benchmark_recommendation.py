"""Deterministic microbenchmarks for the recommendation engine (GB20).

Measures ``bandit.build_recommendation`` on four synthetic ENGINE
FIXTURES. The histories are synthetic by design: seeded uniform random
contexts with a fixed reward, so the benchmark measures the engine
rather than any real practice data. The candidate sets are the real
218-problem bank (or its first 5 problems for the near-exhausted
fixture), so candidate counts are real.

Fixtures:
  empty-history:    fresh state, no observations, all 218 candidates.
  moderate-history: 30 synthetic observations, all 218 candidates.
  near-exhausted:   200 synthetic observations, 5 candidates left.
  full-candidate:   200 synthetic observations, all 218 candidates.

Each fixture reports, as measured (no thresholds, no targets):
  median/p95 wall time per recommendation, peak heap for one call,
  serialized bytes per recommendation record, and the condition
  number of the posterior precision. A decision check confirms the
  timed recommendation still replays to its logged pick.

Run it with ``python bench/benchmark_recommendation.py`` (``--reps``
to change the timed repetitions; defaults are 5 warmup + 50 timed).
The p95 on a shared or throttled machine can be dominated by
scheduling stalls that show up identically before and after a
change; compare medians first and treat p95 as a stability signal,
not a verdict.

Measured on the author's machine at the time of GB20 (medians across
repeated runs of 200 timed calls, seed 7), before the change / after it:
  empty-history:    9.28 ms / 8.7 ms,   peak 18.0 MB / 4.0 MB
  moderate-history: 9.56 ms / 8.9 ms,   peak 18.0 MB / 4.0 MB
  near-exhausted:   3.48 ms / 3.5 ms,   peak  1.3 MB / 1.3 MB
  full-candidate:   8.93 ms / 8.9 ms,   peak 18.0 MB / 4.0 MB
  bytes per record are unchanged (about 62 KB at 218 candidates).
The wall-time gain is small on purpose: the two 10,000-draw Monte
Carlo passes dominate the time and their exact draws are pinned by
the seed/pick/replay invariants, so they were not reworked. The
measured win is peak memory: the estimator now scores the draws in
2,000-row chunks instead of materializing the whole 10,000 x 218
score matrix, and one posterior covariance is reused instead of
inverting the precision three times per recommendation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from grindbandit import bandit, problems  # noqa: E402

BANK = problems.load()
NOW = 1_000_000.0
SEED = 7
WARMUP = 5


def synthetic_history(n_observations: int, seed: int = 7) -> dict:
    """A state with ``n_observations`` synthetic posterior updates.

    Contexts are uniform random, the reward is fixed at 0.3: this is
    a throughput fixture, not a model of real practice.
    """
    state: dict = {}
    rng = np.random.default_rng(seed)
    for _ in range(n_observations):
        x = np.array([rng.random(), rng.random(), rng.random(), rng.random(), 1.0])
        bandit.observe(state, x, 0.3)
    return state


def fixtures() -> dict[str, tuple[dict, list[dict]]]:
    """The four labeled synthetic engine fixtures."""
    return {
        "empty-history": ({}, BANK),
        "moderate-history": (synthetic_history(30), BANK),
        "near-exhausted": (synthetic_history(200), BANK[:5]),
        "full-candidate": (synthetic_history(200), BANK),
    }


def measure(state: dict, candidates: list[dict], reps: int) -> dict:
    """Time, weigh and check one fixture; returns the measured row."""
    for _ in range(WARMUP):
        bandit.build_recommendation(state, candidates, NOW, seed=SEED)
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        rec = bandit.build_recommendation(state, candidates, NOW, seed=SEED)
        times.append((time.perf_counter() - start) * 1000.0)
    times = np.array(times)

    tracemalloc.start()
    rec = bandit.build_recommendation(state, candidates, NOW, seed=SEED)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    _, prec = bandit.get_posterior(state)
    return {
        "median_ms": round(float(np.median(times)), 3),
        "p95_ms": round(float(np.percentile(times, 95)), 3),
        "peak_mb": round(peak / 1e6, 2),
        "bytes_per_recommendation": len(json.dumps(rec)),
        "cond_prec": round(float(np.linalg.cond(prec)), 3),
        "replay_matches_pick": bandit.replay_selection(rec)
        == rec["selected_problem_id"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=50,
                        help="timed repetitions per fixture (default 50)")
    args = parser.parse_args(argv)

    rows = {}
    for name, (state, candidates) in fixtures().items():
        rows[name] = measure(state, candidates, args.reps)
    print(f"{'fixture':<18} {'median ms':>10} {'p95 ms':>10} "
          f"{'peak MB':>8} {'bytes/rec':>10} {'cond(prec)':>11} replay")
    for name, row in rows.items():
        print(f"{name:<18} {row['median_ms']:>10.3f} {row['p95_ms']:>10.3f} "
              f"{row['peak_mb']:>8.2f} {row['bytes_per_recommendation']:>10} "
              f"{row['cond_prec']:>11.3f} {row['replay_matches_pick']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
