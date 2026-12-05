"""Stage 3 GB20: engine profiling and numerical throughput.

The contract is twofold: benchmark the recommendation engine on
deterministic synthetic fixtures, and optimize only measured
bottlenecks. These tests pin the half that must never move: the
decisions. Every pick recorded on the v1 engine (before GB20) is
reproduced exactly after it, across all four fixtures and six seeds,
and the probability estimates and record sizes match within the
small tolerances justified in the module note below (a few rows
flipping under a different BLAS kernel, far below Monte Carlo
error). They also pin the
equivalences the optimizations rely on: chunked scoring counts the
same winners as the full score matrix, a reused mastery snapshot
builds identical contexts, and a reused posterior covariance draws
identical thetas.

The measured numbers themselves live in
``bench/benchmark_recommendation.py`` (run it for the current table);
this file pins only the invariants and one memory guard whose bound
comes from the chunk size, not from a measured target: with 2,000-row
chunks the score matrix is at most about 3.5 MB at the full bank,
so a single full-candidate recommendation must stay well under
10 MB of traced peak heap, against about 18 MB before chunking.

One deliberate looseness: the probability and record-size
comparisons below use tolerances, not exact equality. The estimates
are Monte Carlo with a standard error near 0.005, and the record
embeds probabilities as decimal text, so a last-ulp difference in a
matmul can change a digit's length. The tolerances (5e-4 on a
probability, 256 bytes on a record) are far tighter than the Monte
Carlo error, so they still pin the estimator's behavior. The
chunked-vs-full-matrix comparison, by contrast, is exact: the
estimator scores distinct contexts only and resolves ties by
lowest id, and on these fixtures the gap between distinct contexts
is at least ~1e-6 while the 5-term dot error is ~1e-15, so no BLAS
summation order can flip a winner. Picks stay exact: they come
from one sampled draw with ties broken by lowest id.
"""

import json
import tracemalloc

import numpy as np
import pytest

from grindbandit import bandit, problems

BANK = problems.load()
NOW = 1_000_000.0
SEEDS = (0, 1, 3, 7, 11, 42)

# Picks, record sizes and leading selection probabilities recorded on
# the v1 engine before GB20, from the same synthetic fixtures built
# below. A pick changing here is a decision regression; probabilities
# and sizes are compared within the tolerances in the tests.
GOLDEN = {
    "empty-history": {
        "picks": {0: 2, 1: 2, 3: 2, 7: 1, 11: 2, 42: 2},
        "bytes": 61594,
        "probs_seed8_first5": [
            0.483754159327, 9.786651e-05, 9.786651e-05,
            9.786651e-05, 9.786651e-05,
        ],
    },
    "moderate-history": {
        "picks": {0: 2, 1: 2, 3: 2, 7: 1, 11: 2, 42: 2},
        "bytes": 62047,
        "probs_seed8_first5": [
            0.473771775298, 9.786651e-05, 9.786651e-05,
            9.786651e-05, 9.786651e-05,
        ],
    },
    "near-exhausted": {
        "picks": {0: 1, 1: 1, 3: 1, 7: 1, 11: 1, 42: 1},
        "bytes": 3650,
        "probs_seed8_first5": [
            0.9996001999, 9.9950025e-05, 9.9950025e-05,
            9.9950025e-05, 9.9950025e-05,
        ],
    },
    "full-candidate": {
        "picks": {0: 2, 1: 1, 3: 2, 7: 1, 11: 1, 42: 2},
        "bytes": 61938,
        "probs_seed8_first5": [
            0.481111763555, 9.786651e-05, 9.786651e-05,
            9.786651e-05, 9.786651e-05,
        ],
    },
}


def _synthetic_history(n_observations: int, seed: int = 7) -> dict:
    """Same synthetic-history recipe as the benchmark fixtures."""
    state: dict = {}
    rng = np.random.default_rng(seed)
    for _ in range(n_observations):
        x = np.array([rng.random(), rng.random(), rng.random(), rng.random(), 1.0])
        bandit.observe(state, x, 0.3)
    return state


@pytest.fixture(params=list(GOLDEN))
def fixture(request):
    name = request.param
    if name == "empty-history":
        state, candidates = {}, BANK
    elif name == "moderate-history":
        state, candidates = _synthetic_history(30), BANK
    elif name == "near-exhausted":
        state, candidates = _synthetic_history(200), BANK[:5]
    else:
        state, candidates = _synthetic_history(200), BANK
    return name, state, candidates


def test_golden_picks_unchanged(fixture):
    name, state, candidates = fixture
    for seed in SEEDS:
        rec = bandit.build_recommendation(state, candidates, NOW, seed=seed)
        assert rec["selected_problem_id"] == GOLDEN[name]["picks"][seed]
        assert bandit.replay_selection(rec) == rec["selected_problem_id"]


def test_golden_record_bytes_and_probabilities_unchanged(fixture):
    name, state, candidates = fixture
    rec = bandit.build_recommendation(state, candidates, NOW, seed=42)
    # Record size within a small window, not exact: the record embeds
    # the probability estimates as decimal text, and a last-ulp
    # difference in a matmul can change a digit's length.
    assert abs(len(json.dumps(rec)) - GOLDEN[name]["bytes"]) <= 256
    contexts = [bandit.context(p, state, NOW) for p in candidates]
    probs = bandit.estimate_selection_probabilities(state, contexts, seed=8)
    # Tolerance 5e-4, far below the Monte Carlo standard error near
    # 0.005: a few near-tie rows flipping under a different BLAS
    # kernel moves a probability by about 1e-4 each.
    assert probs[:5] == pytest.approx(GOLDEN[name]["probs_seed8_first5"], abs=5e-4)
    assert sum(probs) == pytest.approx(1.0, abs=1e-12)


def test_chunked_scoring_counts_match_full_matrix(fixture):
    name, state, candidates = fixture
    contexts = [bandit.context(p, state, NOW) for p in candidates]
    X = np.asarray(contexts, dtype=float)
    mean, cov = bandit.posterior_covariance(state)
    # Lowest index carrying each distinct context, and each
    # candidate's distinct-context id: the documented tie-break, so
    # the reference resolves tied rows the same way the estimator
    # now does.
    _, first_idx, inverse = np.unique(
        X, axis=0, return_index=True, return_inverse=True
    )
    for seed in (0, 7, 8, 42):
        rng = np.random.default_rng(seed)
        thetas = rng.multivariate_normal(mean, cov, size=bandit.PROBABILITY_SAMPLES)
        # Reference: one unchunked score matrix, as the v1 code did,
        # with each row's win assigned to the lowest-index candidate
        # carrying the winning context.
        winners = np.argmax(thetas @ X.T, axis=1)
        full = np.bincount(
            first_idx[inverse[winners]], minlength=len(contexts)
        ).astype(float)
        probs, _ = bandit.estimate_selection_probabilities_with_error(
            state, contexts, seed=seed
        )
        # Undo the add-one smoothing to recover the raw win counts;
        # rint absorbs float round-trip error, counts are integers.
        chunked_counts = np.rint(
            np.asarray(probs) * (bandit.PROBABILITY_SAMPLES + len(contexts)) - 1.0
        )
        # Exact equality, not a tolerance: the estimator scores
        # distinct contexts only, and on these fixtures the gap
        # between distinct contexts is at least ~1e-6 while the
        # 5-term dot error is ~1e-15, so no BLAS summation order can
        # flip a winner. A failure here is a real chunking bug, not
        # numerical noise. (An earlier version of this test allowed
        # 10 rows: every row is an exact tie inside the winning
        # context group on these fixtures, and CI's BLAS handed up
        # to 20 tied rows to a higher-index sibling between the
        # chunked and full-matrix GEMMs.)
        assert np.array_equal(chunked_counts, full)
        assert chunked_counts.sum() == full.sum() == bandit.PROBABILITY_SAMPLES


def test_reused_mastery_snapshot_builds_identical_contexts(fixture):
    name, state, candidates = fixture
    from grindbandit import mastery as mst

    topics = sorted({t for p in candidates for t in p["topics"]})
    cache = {t: mst.mean(state, t, NOW) for t in topics}
    for problem in candidates:
        fresh = bandit.context(problem, state, NOW)
        cached = bandit.context(problem, state, NOW, cache)
        assert np.array_equal(fresh, cached)
        assert np.array_equal(
            bandit.context_v1(problem, state, NOW),
            bandit.context_v1(problem, state, NOW, cache),
        )


def test_reused_covariance_draws_identical_thetas(fixture):
    name, state, candidates = fixture
    mean, cov = bandit.posterior_covariance(state)
    for seed in (0, 7, 42):
        assert np.array_equal(
            bandit.sample_theta(state, seed=seed, cov=cov),
            bandit.sample_theta(state, seed=seed),
        )
    contexts = [bandit.context(p, state, NOW) for p in candidates]
    assert bandit.estimate_selection_probabilities(
        state, contexts, seed=8, cov=cov
    ) == bandit.estimate_selection_probabilities(state, contexts, seed=8)


def test_full_candidate_peak_memory_stays_chunked(fixture):
    name, state, candidates = fixture
    if name != "full-candidate":
        pytest.skip("memory guard applies to the full-candidate fixture")
    tracemalloc.start()
    bandit.build_recommendation(state, candidates, NOW, seed=7)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # Bound from the chunk size (2,000 x 218 float64 is about 3.5 MB),
    # not from a measured target; the unchunked engine peaked near 18 MB.
    assert peak < 10_000_000


def test_posterior_cholesky_factor_reconstructs_covariance(fixture):
    name, state, candidates = fixture
    _, cov = bandit.posterior_covariance(state)
    factor = bandit.posterior_cholesky(state)
    assert np.allclose(factor @ factor.T, cov, rtol=1e-12, atol=1e-12)


def test_analytic_pair_oracle_degenerate_cases_still_stable():
    cov0 = np.zeros((5, 5))
    e0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    zero = np.zeros(5)
    # Zero covariance is not positive definite, so the Cholesky path
    # must fall back to the quadratic form and keep the stable answers.
    assert bandit.analytic_pair_selection_probability(e0, cov0, e0, zero) == 1.0
    assert bandit.analytic_pair_selection_probability(-e0, cov0, e0, zero) == 0.0
    assert bandit.analytic_pair_selection_probability(zero, cov0, e0, zero) == 0.5


def test_posterior_conditioning_is_finite_on_fixtures(fixture):
    name, state, candidates = fixture
    _, prec = bandit.get_posterior(state)
    cond = float(np.linalg.cond(prec))
    assert np.isfinite(cond) and cond >= 1.0
