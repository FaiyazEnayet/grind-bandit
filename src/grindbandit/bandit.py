"""Thompson sampling for a linear bandit over practice problems.

The model: expected learning gain from a problem is linear in a small
context vector, reward = theta . x. Theta has a Gaussian posterior that
starts at zero (no assumptions) and updates with every logged attempt.
To pick, we sample one theta from the posterior and take the argmax.
Early on the posterior is wide, so sampling explores. As evidence
accumulates it concentrates, so sampling exploits. That is the whole
explore/exploit tradeoff, handled by Bayes instead of a tuning knob.

Context features, all in [0, 1]:
  gap_min:          1 - mastery of the problem's weakest topic
  gap_mean:         1 - mean mastery across the problem's topics
  difficulty_match: how well the problem's difficulty fits the level the
                    user's mastery implies (see target_difficulty). This
                    is the difficulty auto adjustment: cross a mastery
                    threshold and harder problems start scoring higher.
  recency:          days since the least recently practiced topic on
                    the problem, capped at 30. A topic that has never
                    been practiced counts as the full 30: an untouched
                    topic is the stalest signal a problem can carry,
                    so recency tracks the stalest topic, not the
                    freshest one. (Under context-v1 this feature took
                    the most recent practice across topics and ignored
                    never-practiced topics entirely; context_v1 and
                    replay_selection_v1 below preserve that layout so
                    v1 records still replay.)
  bias:             constant 1, lets the model learn a global offset.

Reward: the change in mastery of the problem's weakest topic caused by
the attempt, clipped to [-1, 1]. Solving grows mastery (positive
reward), failing shrinks it (negative reward). The bandit learns which
contexts produce learning, not just which problems get solved. Note
the reward is model-derived: it is computed by the same mastery model
the selector uses, so by itself it is not independent evidence that a
recommendation caused learning. Every recommendation is therefore
logged in full (see build_recommendation) so picks can be audited and
reconstructed, and delayed transfer quiz outcomes are stored
separately as observational records that never feed this reward.
"""

from __future__ import annotations

import math
import uuid

import numpy as np

FEATURES = ["gap_min", "gap_mean", "difficulty_match", "recency", "bias"]
D = len(FEATURES)

# Version of the context/feature layout produced by context(). Bump this
# whenever FEATURES or context() changes, so recommendation records logged
# under older layouts stay interpretable; a record replays only under the
# version that produced it.
FEATURE_VERSION = "context-v2"

# The previous layout. Its recency feature used the most recent practice
# across a problem's topics and ignored never-practiced topics. Records
# logged under it still replay through replay_selection_v1.
FEATURE_VERSION_V1 = "context-v1"

# Days after a solved problem's last attempt before it comes due for
# spaced review (see cli.assess_eligibility). Configurable per state via
# state["config"]["review_interval_days"]. This default is a starting
# heuristic chosen for a daily practice habit, NOT a validated optimum:
# no retention measurement has been fitted to it.
REVIEW_INTERVAL_DAYS = 7.0

# Monte Carlo draws used to estimate per-candidate selection probabilities.
PROBABILITY_SAMPLES = 10_000

# Rows of sampled thetas scored per chunk in
# estimate_selection_probabilities_with_error. One chunk's score matrix
# is 2,000 x candidates float64 (about 3.5 MB at the full 218-candidate
# bank), against about 17 MB for the whole 10,000-row matrix. Smaller
# chunks were measured and cost real time in per-call BLAS overhead
# (1,000-row chunks run about 1 ms slower per estimate than the full
# matrix on this machine); 2,000 rows keeps most of the memory saving
# for about half a millisecond.
_SCORE_CHUNK_ROWS = 2_000

# Posterior draws used to report the uncertainty of an explanation's
# sampled score. At least 1,000 by contract; 10,000 matches the
# selection-probability estimates and keeps the reported spread stable.
EXPLANATION_UNCERTAINTY_SAMPLES = 10_000

# A pick counts as exploration while the posterior standard deviation of
# its sampled score is at least this many reward units. Rewards are
# clipped to [-1, 1], so 0.5 means the model cannot place the expected
# gain within half the reward range: the draw, not learned differences,
# is doing most of the deciding.
EXPLORATION_SCORE_SD = 0.5

LAMBDA = 1.0    # prior precision: how skeptical we start
SIGMA2 = 0.1    # assumed reward noise variance
RECENCY_CAP_DAYS = 30.0

DIFFICULTY_NUM = {"Easy": 0.0, "Medium": 0.5, "Hard": 1.0}


def target_difficulty(mastery: float) -> float:
    """Difficulty level the user's mastery implies, on the 0/0.5/1 scale."""
    if mastery < 0.4:
        return 0.0
    if mastery < 0.7:
        return 0.5
    return 1.0


def weakest_topic(problem: dict, topic_mastery: dict) -> str:
    return min(problem["topics"], key=lambda t: topic_mastery.get(t, 0.5))


def review_interval_days(state: dict) -> float:
    """Spaced-review interval in force for this state, in days.

    A configured value must be a positive, finite number of days.
    Zero or a negative interval would make every solved problem due
    for review immediately and erase the spacing the policy exists
    to create, and a non-finite or non-numeric value would quietly
    disable or corrupt eligibility, so each is refused by name.
    """
    config = state.get("config", {})
    if not isinstance(config, dict):
        raise ValueError(f"state config must be an object, got {config!r}")
    value = config.get("review_interval_days", REVIEW_INTERVAL_DAYS)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"config review_interval_days must be a positive number "
            f"of days, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"config review_interval_days must be a positive number "
            f"of days, got {value!r}")
    return value


def _context(problem: dict, state: dict, now: float, version: str,
             mastery_by_topic: dict | None = None) -> np.ndarray:
    from . import mastery as mst

    if mastery_by_topic is None:
        tm = {t: mst.mean(state, t, now) for t in problem["topics"]}
    else:
        # Reuse the caller-supplied per-topic mastery snapshot. Topics
        # missing from it are computed the same way as always, so the
        # result is identical to computing every topic fresh; this only
        # avoids recomputing the same decayed mastery once per problem
        # that shares the topic.
        tm = {
            t: mastery_by_topic[t] if t in mastery_by_topic
            else mst.mean(state, t, now)
            for t in problem["topics"]
        }
    ms = list(tm.values())
    gap_min = 1.0 - min(ms)
    gap_mean = 1.0 - sum(ms) / len(ms)
    weak_m = min(ms)
    dmatch = 1.0 - abs(DIFFICULTY_NUM[problem["difficulty"]] - target_difficulty(weak_m))
    lasts = [state.get("topics", {}).get(t, {}).get("last_ts") for t in problem["topics"]]
    if version == FEATURE_VERSION_V1:
        # v1 semantics: days since the most recent practice across the
        # problem's topics; never-practiced topics do not count at all.
        if all(last is None for last in lasts):
            recency = 1.0
        else:
            days = min((now - last) / 86400.0 for last in lasts if last is not None)
            recency = min(max(days, 0.0), RECENCY_CAP_DAYS) / RECENCY_CAP_DAYS
    else:
        # Current semantics: days since the least recently practiced
        # topic; a never-practiced topic counts as the full cap.
        days = max(
            RECENCY_CAP_DAYS if last is None else (now - last) / 86400.0
            for last in lasts
        )
        recency = min(max(days, 0.0), RECENCY_CAP_DAYS) / RECENCY_CAP_DAYS
    return np.array([gap_min, gap_mean, dmatch, recency, 1.0])


def context(problem: dict, state: dict, now: float,
            mastery_by_topic: dict | None = None) -> np.ndarray:
    return _context(problem, state, now, FEATURE_VERSION, mastery_by_topic)


def context_v1(problem: dict, state: dict, now: float,
               mastery_by_topic: dict | None = None) -> np.ndarray:
    """The context-v1 layout, preserved so v1 records stay interpretable."""
    return _context(problem, state, now, FEATURE_VERSION_V1, mastery_by_topic)


def get_posterior(state: dict) -> tuple[np.ndarray, np.ndarray]:
    """Returns (mean, precision). Initializes a skeptical prior on first use."""
    b = state.setdefault("bandit", {})
    if "mean" not in b:
        b["mean"] = [0.0] * D
        b["prec"] = (np.eye(D) * LAMBDA).tolist()
    return np.array(b["mean"]), np.array(b["prec"])


def observe(state: dict, x: np.ndarray, reward: float) -> None:
    """Bayesian linear regression update for one (context, reward) pair."""
    mean, prec = get_posterior(state)
    prec_new = prec + np.outer(x, x) / SIGMA2
    rhs = prec @ mean + x * (reward / SIGMA2)
    mean_new = np.linalg.solve(prec_new, rhs)
    state["bandit"]["mean"] = mean_new.tolist()
    state["bandit"]["prec"] = prec_new.tolist()


def posterior_covariance(state: dict) -> tuple[np.ndarray, np.ndarray]:
    """Returns (mean, covariance) of the current posterior.

    The covariance is the inverse of the stored precision, computed
    once so a caller that draws several times from the same posterior
    can reuse the exact same array instead of inverting again. The
    draws themselves still go through ``rng.multivariate_normal`` on
    this covariance: the recorded seed/pick/replay invariants pin the
    exact draws, so the factorization is not swapped for a Cholesky
    factor here (it differs in the last ulp and would move the picks).
    Where a Cholesky factor is mathematically equivalent and no draw
    depends on it, see ``posterior_cholesky``.
    """
    mean, prec = get_posterior(state)
    return mean, np.linalg.inv(prec)


def posterior_cholesky(state: dict) -> np.ndarray:
    """Cholesky factor L of the posterior covariance, so cov = L L^T.

    Used where a quadratic form in the covariance is needed without
    drawing from it: with d a fixed vector, d^T cov d = ||L^T d||^2,
    which stays accurate when the posterior concentrates and the
    explicit quadratic form loses precision. Raises LinAlgError when
    the covariance is not positive definite.
    """
    _, cov = posterior_covariance(state)
    return np.linalg.cholesky(cov)


def sample_theta(state: dict, seed: int | None = None,
                 cov: np.ndarray | None = None) -> np.ndarray:
    """Draw one theta from the posterior.

    ``cov`` may carry a covariance already computed for this posterior
    (see ``posterior_covariance``); it must be the exact inverse of the
    stored precision, so the draw is identical to computing it here.
    """
    mean, prec = get_posterior(state)
    if cov is None:
        cov = np.linalg.inv(prec)
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(mean, cov)


def score(theta: np.ndarray, x: np.ndarray) -> float:
    return float(theta @ x)


def analytic_pair_selection_probability(
    mean: np.ndarray,
    cov: np.ndarray,
    x1: np.ndarray,
    x2: np.ndarray,
) -> float:
    """Exact probability that candidate 1 beats candidate 2 for fixed contexts.

    With theta ~ N(mu, Sigma) and d = x1 - x2, the score difference
    theta^T d is normal with mean mu^T d and variance d^T Sigma d, so
    P(select 1) = Phi(mu^T d / sqrt(d^T Sigma d)) whenever that variance
    is strictly positive. Continuous ties have probability zero and are
    ignored. Degenerate cases are stable by construction: with no spread
    in the score difference the draw is the mean, so the sign of
    mu^T d decides, and an exact tie (including identical contexts,
    where d = 0) is reported as 0.5.
    """
    mu = np.asarray(mean, dtype=float)
    sigma = np.asarray(cov, dtype=float)
    d = np.asarray(x1, dtype=float) - np.asarray(x2, dtype=float)
    mean_diff = float(mu @ d)
    # Variance of the score difference via the Cholesky factor of the
    # covariance, ||L^T d||^2, rather than the explicit quadratic form
    # d^T Sigma d: the two are mathematically equal, and the factored
    # form stays accurate when the posterior concentrates. A covariance
    # that is not positive definite (the degenerate zero-variance
    # cases) falls back to the quadratic form, which is exactly zero
    # there and keeps the stable branches below.
    try:
        factor = np.linalg.cholesky(sigma)
        var = float(np.sum((factor.T @ d) ** 2))
    except np.linalg.LinAlgError:
        var = float(d @ sigma @ d)
    if var <= 0.0:
        if mean_diff > 0.0:
            return 1.0
        if mean_diff < 0.0:
            return 0.0
        return 0.5
    return 0.5 * (1.0 + math.erf(mean_diff / math.sqrt(2.0 * var)))


def estimate_selection_probabilities_with_error(
    state: dict,
    contexts: list[np.ndarray],
    seed: int,
    samples: int = PROBABILITY_SAMPLES,
    cov: np.ndarray | None = None,
) -> tuple[list[float], list[float]]:
    """Monte Carlo selection probabilities plus a separate error estimate.

    Same draws as estimate_selection_probabilities: `samples` thetas from
    the current posterior on a private RNG stream seeded by `seed`. The
    first return value is the add-one smoothed win frequency, the second
    is the simulation standard error of the raw win frequency,
    sqrt(p (1 - p) / samples), one per candidate. The error is reported
    separately from the smoothed probability on purpose: it measures how
    far the Monte Carlo estimate itself could be from the exact value,
    and it does not include the smoothing shift, which is at most
    1 / (samples + number of candidates) and is accounted for as its own
    term when comparing against the analytic oracle. The error is zero
    when a raw win frequency is pinned at 0 or 1.
    """
    mean, prec = get_posterior(state)
    if cov is None:
        cov = np.linalg.inv(prec)
    rng = np.random.default_rng(seed)
    thetas = rng.multivariate_normal(mean, cov, size=samples)
    X = np.asarray(contexts, dtype=float)
    # Collapse bitwise-identical context rows before scoring. In exact
    # arithmetic identical contexts score identically, so the win
    # belongs to the lowest-index candidate carrying that context,
    # which is the documented tie-break (ties resolve by lowest id,
    # as in the pick itself). Without this, a 1-ulp BLAS rounding
    # difference between the 2,000-row chunk GEMM and the full-matrix
    # GEMM can hand a tied row to a higher-index sibling: on the
    # fixtures every row is an exact tie inside the winning group
    # (with an empty history only two distinct contexts cover all 218
    # candidates), while the gap between distinct contexts is at
    # least ~1e-6, ten orders of magnitude above the dot-product
    # error, so scoring distinct contexts makes chunked and
    # full-matrix agree exactly on any BLAS.
    distinct, first_idx = np.unique(X, axis=0, return_index=True)
    # Score in row chunks instead of materializing the whole
    # (samples x distinct-contexts) matrix at once: with 10,000 draws
    # against 218 candidates the full matrix is ~17 MB of float64,
    # while the draws themselves are 0.4 MB. Each row's argmax depends
    # only on that row, so chunking changes no winner and no count;
    # the draws still come from one multivariate_normal call on the
    # same seed, so the estimates are identical to the unchunked
    # computation.
    counts = np.zeros(len(contexts), dtype=float)
    for start in range(0, samples, _SCORE_CHUNK_ROWS):
        winners = np.argmax(
            thetas[start:start + _SCORE_CHUNK_ROWS] @ distinct.T, axis=1
        )
        counts += np.bincount(first_idx[winners], minlength=len(contexts))
    raw = counts / samples
    probs = ((counts + 1.0) / (samples + len(contexts))).tolist()
    ses = np.sqrt(raw * (1.0 - raw) / samples).tolist()
    return probs, ses


def estimate_selection_probabilities(
    state: dict,
    contexts: list[np.ndarray],
    seed: int,
    samples: int = PROBABILITY_SAMPLES,
    cov: np.ndarray | None = None,
) -> list[float]:
    """Monte Carlo estimate of each candidate's probability of being picked.

    Draws `samples` thetas from the current posterior on a private RNG
    stream seeded by `seed`, so estimating never perturbs the stream used
    for the actual Thompson draw. The estimate is the win frequency with
    add-one (Laplace) smoothing, so every candidate gets a value in (0, 1)
    and the values sum to 1. Candidates must be ordered by problem id so
    ties resolve the same way as the actual pick (lowest id wins). These
    are probabilities under the model posterior, not measured frequencies
    and not evidence about learning. For the simulation error of each
    estimate, see estimate_selection_probabilities_with_error; for the
    exact two-candidate value, see analytic_pair_selection_probability.
    """
    probs, _ = estimate_selection_probabilities_with_error(
        state, contexts, seed, samples, cov=cov
    )
    return probs


def build_recommendation(
    state: dict,
    candidates: list[dict],
    now: float,
    seed: int,
    review_mode: bool = False,
    samples: int = PROBABILITY_SAMPLES,
    policy: dict | None = None,
) -> dict:
    """Make a Thompson pick and return a self-contained log record for it.

    The record carries everything needed to reconstruct the pick later:
    the feature version, the RNG seed of the actual draw, the posterior
    snapshot, the per-topic snapshot, and every candidate's context
    vector. Selection probabilities are Monte Carlo estimates from the
    posterior, computed on a separate RNG stream so that estimating them
    does not change the draw itself. When the caller passes the
    eligibility policy it used (see cli.assess_eligibility), the record
    also carries that policy verbatim and each candidate's eligibility
    class and reason, so the logged eligible set can be checked against
    the candidates the policy produced. The record's ``review_mode``
    describes the selected pick, never the candidate pool: when a
    policy is passed it is derived from the winner's eligibility
    class, so a new-practice pick made while some other problem was
    due for review is not logged as a review. The ``review_mode``
    argument is only the fallback for policy-less records, where the
    caller is the only source that knows what the pick was.
    """
    from . import mastery as mst

    ordered = sorted(candidates, key=lambda p: p["id"])
    # One mastery snapshot for the whole recommendation: every
    # candidate context and the explanation read the same per-topic
    # values, computed once instead of once per problem sharing the
    # topic. The snapshot is read-only here; the state is not mutated
    # while the recommendation is built, so the values are the same as
    # computing them fresh for each problem.
    topic_names = sorted({t for p in ordered for t in p["topics"]})
    mastery_by_topic = {t: mst.mean(state, t, now) for t in topic_names}
    contexts = [context(p, state, now, mastery_by_topic) for p in ordered]
    # One posterior covariance for the pick draw and the explanation
    # uncertainty, which both draw from this same posterior, so
    # inverting the precision twice is redundant. The array is reused
    # as-is, so both draws are identical to inverting again at each
    # site. The probability estimator is called without it on purpose:
    # it keeps its own inversion so it stays replaceable (its callers
    # may mock it, and a mocked estimator must never change the pick),
    # and a 5x5 inversion is not a measured bottleneck.
    mean, prec = get_posterior(state)
    cov = np.linalg.inv(prec)
    estimate_seed = (int(seed) + 1) % (2**63)
    probs = estimate_selection_probabilities(
        state, contexts, seed=estimate_seed, samples=samples
    )
    theta = sample_theta(state, seed=seed, cov=cov)
    scores = [score(theta, x) for x in contexts]
    winner = min(range(len(ordered)), key=lambda i: (-scores[i], ordered[i]["id"]))
    explanation_seed = (int(seed) + 2) % (2**63)
    explanation = explain_sampled(
        ordered[winner], state, now, theta, uncertainty_seed=explanation_seed,
        mastery_by_topic=mastery_by_topic, cov=cov,
    )

    topics_snapshot = {}
    for t in topic_names:
        info = state.get("topics", {}).get(t, {})
        topics_snapshot[t] = {
            "alpha": info.get("alpha", 1.0),
            "beta": info.get("beta", 1.0),
            "last_ts": info.get("last_ts"),
            "mastery": mastery_by_topic[t],
        }

    selected_review_mode = bool(review_mode)
    if policy is not None:
        eligibility = {
            e["problem_id"]: e for e in policy.get("eligibility", [])
        }
        winner_entry = eligibility.get(ordered[winner]["id"])
        if winner_entry is not None:
            selected_review_mode = (
                winner_entry.get("class") == "due_review")

    record = {
        "id": f"rec-{uuid.uuid4().hex[:12]}",
        "ts": now,
        "feature_version": FEATURE_VERSION,
        "feature_names": list(FEATURES),
        "seed": int(seed),
        "review_mode": selected_review_mode,
        "posterior": {"mean": mean.tolist(), "prec": prec.tolist()},
        "topics": topics_snapshot,
        "probability_estimate": {
            "method": "monte_carlo_posterior_resampling_add_one_smoothed",
            "samples": samples,
            "seed": estimate_seed,
            "note": "Model estimate of how likely each candidate was to be "
                    "picked under the current posterior. Not a measured "
                    "frequency and not evidence of learning benefit.",
        },
        "candidates": [
            {
                "problem_id": p["id"],
                "title": p["title"],
                "difficulty": p["difficulty"],
                "topics": list(p["topics"]),
                "context": [float(v) for v in x],
                "estimated_selection_probability": probs[i],
                "sampled_score": scores[i],
                "selected": i == winner,
            }
            for i, (p, x) in enumerate(zip(ordered, contexts))
        ],
        "selected_problem_id": ordered[winner]["id"],
        "explanation": explanation,
    }
    if policy is not None:
        by_id = {e["problem_id"]: e for e in policy["eligibility"]}
        for cand in record["candidates"]:
            entry = by_id[cand["problem_id"]]
            cand["eligibility_class"] = entry["class"]
            cand["eligibility_reason"] = entry["reason"]
        record["policy"] = policy
    return record


def _replay(record: dict, version: str) -> int:
    if record.get("feature_version") != version:
        raise ValueError(
            f"record was logged under {record.get('feature_version')!r}, "
            f"this path replays {version!r}"
        )
    snapshot = {"bandit": {"mean": record["posterior"]["mean"],
                           "prec": record["posterior"]["prec"]}}
    theta = sample_theta(snapshot, seed=record["seed"])
    best_key = None
    best_id = None
    for cand in record["candidates"]:
        s = score(theta, np.asarray(cand["context"], dtype=float))
        key = (-s, cand["problem_id"])
        if best_key is None or key < best_key:
            best_key = key
            best_id = cand["problem_id"]
    return best_id


def replay_selection(record: dict) -> int:
    """Reconstruct the selected problem id from a logged recommendation.

    Uses only the record: the posterior snapshot, the candidate context
    vectors, and the recorded seed. Mirrors the selection rule in
    build_recommendation (highest sampled score, ties to the lowest id).
    Records logged under context-v1 dispatch to the preserved v1 path;
    records from any other version are rejected.
    """
    version = record.get("feature_version")
    if version == FEATURE_VERSION_V1:
        return replay_selection_v1(record)
    if version != FEATURE_VERSION:
        raise ValueError(
            f"record was logged under {version!r}, this code replays "
            f"{FEATURE_VERSION!r} and {FEATURE_VERSION_V1!r}"
        )
    return _replay(record, FEATURE_VERSION)


def replay_selection_v1(record: dict) -> int:
    """Replay a context-v1 record under the preserved v1 semantics.

    The selection rule is unchanged across versions; what v1 pins is
    the context layout the logged candidate vectors were computed
    under (see context_v1), which is why the record's feature version
    gates this path.
    """
    return _replay(record, FEATURE_VERSION_V1)


def explain_sampled(
    problem: dict,
    state: dict,
    now: float,
    theta: np.ndarray,
    uncertainty_seed: int = 0,
    uncertainty_samples: int = EXPLANATION_UNCERTAINTY_SAMPLES,
    mastery_by_topic: dict | None = None,
    cov: np.ndarray | None = None,
) -> dict:
    """Explain a pick from the sampled theta that actually drove it.

    The driver is the feature with the largest sampled contribution
    theta_i * x_i for this draw, never a posterior-mean ranking, so the
    explanation cannot credit a factor that did not drive the realized
    draw. When even the largest contribution is not positive, no
    feature pushed the score up in this draw, and the lines say so
    with the intercept instead of crediting the least negative
    feature. The recency line reports the stalest topic, matching
    the context-v2 recency feature, and names never-practiced topics
    rather than hiding them behind a fresher topic. Contributions
    plus the intercept sum exactly to the sampled
    score. Uncertainty comes from resampling the posterior (seed
    recorded) and is reported as a model estimate, never as observed
    proficiency. A pick is labeled exploration while the posterior
    standard deviation of its sampled score is at least
    EXPLORATION_SCORE_SD, meaning the draw rather than learned
    differences did most of the deciding.
    """
    from . import mastery as mst

    theta = np.asarray(theta, dtype=float)
    x = context(problem, state, now, mastery_by_topic)
    contributions = {
        name: float(theta[i] * x[i]) for i, name in enumerate(FEATURES[:4])
    }
    intercept = float(theta[4] * x[4])
    sampled = float(theta @ x)
    driver = FEATURES[int(np.argmax(theta[:4] * x[:4]))]

    mean, prec = get_posterior(state)
    if cov is None:
        cov = np.linalg.inv(prec)
    rng = np.random.default_rng(uncertainty_seed)
    thetas = rng.multivariate_normal(mean, cov, size=uncertainty_samples)
    scores = thetas @ x
    sd = float(scores.std())
    uncertainty = {
        "method": "posterior_resampling",
        "samples": int(uncertainty_samples),
        "seed": int(uncertainty_seed),
        "score_mean": float(scores.mean()),
        "score_sd": sd,
        "score_p10": float(np.percentile(scores, 10)),
        "score_p90": float(np.percentile(scores, 90)),
    }
    exploration = sd >= EXPLORATION_SCORE_SD

    tm = {
        t: mastery_by_topic[t] if mastery_by_topic is not None and t in mastery_by_topic
        else mst.mean(state, t, now)
        for t in problem["topics"]
    }
    weak = weakest_topic(problem, tm)
    lines = [f"weakest topic here: {weak} (modeled mastery {tm[weak]:.0%})"]

    lasts = [state.get("topics", {}).get(t, {}).get("last_ts") for t in problem["topics"]]
    never = [t for t, last in zip(problem["topics"], lasts) if last is None]
    if len(never) == len(lasts):
        lines.append("you have never practiced these topics")
    elif never:
        lines.append(f"never practiced: {', '.join(never)}")
    else:
        # The recency feature tracks the stalest topic, so the line
        # reports that topic's age, not the freshest topic's.
        days = max((now - last) / 86400.0 for last in lasts)
        lines.append(
            f"stalest topic last touched {int(days)} days ago"
            if days >= 1 else "all topics practiced today")

    names = {
        "gap_min": "attacking your biggest gap",
        "gap_mean": "broad room to grow across these topics",
        "difficulty_match": f"difficulty {problem['difficulty']} fits your level",
        "recency": "spaced repetition: this topic is getting stale",
    }
    if contributions[driver] > 0:
        lines.append(names[driver])
    else:
        lines.append(
            "no context feature pushed this score up in the sampled "
            f"draw; the largest feature contribution was {driver} at "
            f"{contributions[driver]:.2f}, and the intercept "
            f"contributed {intercept:.2f}")
    if exploration:
        lines.append(
            "exploration: the model is still uncertain here, so this pick "
            "tests a weakly evidenced option"
        )
    lines.append(
        f"model uncertainty in this score: sd {sd:.2f} "
        f"(10th to 90th percentile {uncertainty['score_p10']:.2f} to "
        f"{uncertainty['score_p90']:.2f}); a model estimate, not a measured result"
    )
    return {
        "sampled_score": sampled,
        "contributions": contributions,
        "intercept": intercept,
        "driver": driver,
        "driver_contribution": contributions[driver],
        "exploration": exploration,
        "uncertainty": uncertainty,
        "lines": lines,
    }


def explain(
    problem: dict,
    state: dict,
    now: float,
    theta: np.ndarray,
    uncertainty_seed: int = 0,
    uncertainty_samples: int = EXPLANATION_UNCERTAINTY_SAMPLES,
    mastery_by_topic: dict | None = None,
    cov: np.ndarray | None = None,
) -> list[str]:
    """Human readable reasons, from the sampled theta that drove the pick.

    theta is required: deriving reasons from the posterior mean could
    credit a factor that did not drive the realized draw. Callers that
    hold the recommendation record should print the record's
    explanation lines instead, so the shown text is exactly the logged one.
    """
    return explain_sampled(
        problem, state, now, theta, uncertainty_seed, uncertainty_samples,
        mastery_by_topic=mastery_by_topic, cov=cov,
    )["lines"]
