"""Contextual doubly robust policy learning with an honest gate.

The context-free estimators in ``ope_estimators`` evaluate one
distribution over actions. The live bandit is contextual: every
recommendation record carries a candidate set, a context vector per
candidate, and an estimated selection probability per candidate.
This module learns a contextual policy from such logs and decides
whether it may replace an incumbent, under the same rule as the
rest of the OPE study: refuse first, estimate second, and never
let a refusal look like a lift.

Policy class: softmax over a linear score, pi(a | x) proportional
to exp(theta . x_a / temperature), over each row's own candidate
set. The incumbent is a theta in the same class (zeros, the
uniform policy over candidates, by default). A feature that is
constant within every row, like the bias feature of context-v2,
shifts every candidate's score equally and cannot change the
policy: its theta component is unidentifiable, is frozen at the
incumbent value, and is reported by name or index.

Learning maximizes a cross-fitted doubly robust objective on a
learning split only:

    mean_i [ sum_a pi(a | x_i) q(x_i, a)
             + min(pi(a_i | x_i) / mu_i, cap) (r_i - q(x_i, a_i)) ]
    - penalty / 2 * ||theta - theta_incumbent||^2

where q is a ridge reward model on candidate contexts, fitted out
of fold so a row never scores itself, mu_i is the logged
propensity of the chosen candidate, and the importance ratio is
capped at a declared cap during learning so a handful of rare
rows cannot drag theta. The capped fraction at the optimum is
reported. Optimization is deterministic Adam from the incumbent
and from the ridge reward weights, keeping the best iterate seen.

Adoption is decided on an evaluation split the learner never saw.
Rows are split by cluster (``cluster_id`` when every row carries
one, otherwise the attempt id), so the same learner can never sit
on both sides of the split or of a cross-fitting fold. On the
evaluation split the frozen learned policy and the incumbent are
both scored with cross-fitted doubly robust pseudo-outcomes, the
difference is paired row by row, and its standard error is
cluster-robust. The learned policy is adopted only when every
diagnostic passes and the lower bound of the 95 percent interval
for the difference clears a declared margin. Selecting a policy
and grading it on the same rows would inflate the difference by
the winner's curse; the split is what makes the verdict honest.

The gate refuses, with named reasons and no numeric policy value,
when the log cannot identify the comparison: malformed or coerced
rows (booleans, strings, NaN, duplicate attempt ids), candidate
propensities that do not sum to 1 or put zero mass on a candidate
the softmax policy would still pick with positive probability, a
chosen action outside the candidate set, mixed feature versions
or feature names (one theta cannot span two context layouts),
contexts timestamped after exposure or outcomes before it
(leakage), propensity Monte Carlo error that is uncheckable,
inconsistent with its sample count, or too large, a potential
importance weight pi(a | x) / mu(a | x) above the hard cap for
either policy (checked over every candidate, not only the chosen
one, so unserved support cannot hide), a collapsed effective
sample size, or splits too thin to learn or judge on. Propensity
clipping for the evaluation pseudo-outcomes is declared exactly
as in ``ope_estimators`` and never rescues a log past the gate,
which judges unclipped weights.

``contextual_rows`` adapts real recommendation records plus
caller-supplied outcomes into these rows, so the machinery runs
on the record format the engine actually logs. Nothing here
estimates anything from real practice data yet: the scripted
history is far too thin to split, and the gate says so. The
machinery is validated on synthetic contextual logs with a known
ground truth, where the learned policy's true value, the interval
coverage, and the false-adoption rate under a null world are all
checked against the truth.

Scope limits, stated plainly: rows are treated as exchangeable
across clusters, so temporal drift within a learner and
sequential effects of one recommendation on the next context are
outside the estimand; the reward model is linear in the logged
context; and the logging propensities are taken as known up to
their recorded Monte Carlo error, which the gate bounds but the
pseudo-outcomes do not propagate.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

from grindbandit.research import ope_diagnostics as od
from grindbandit.research import ope_estimators as oe

# Minimum rows on each side of the split. Below this the learning
# objective and the evaluation interval are both too thin to mean
# anything, so the gate refuses instead of grading noise.
MIN_SPLIT_ROWS = 30

# Minimum evaluation clusters for a cluster-robust interval. With
# one cluster (a single learner's log) there is no honest
# split-sample verdict at all.
MIN_EVAL_CLUSTERS = 10

# Declared defaults, set before any data is looked at.
DEFAULT_TEMPERATURE = 1.0
DEFAULT_PENALTY = 0.01
DEFAULT_MARGIN = 0.0
DEFAULT_RIDGE_LAMBDA = 1.0
DEFAULT_WEIGHT_CAP = od.WEIGHT_CAP
DEFAULT_ITERATIONS = 300
DEFAULT_LEARNING_RATE = 0.1
DEFAULT_LEARN_FRACTION = 0.5

# Candidate propensities must describe a distribution.
CANDIDATE_SUM_TOLERANCE = 1e-6

# A feature whose within-row range never exceeds this is constant
# within every row and cannot move a softmax policy.
CONSTANT_FEATURE_TOLERANCE = 1e-12

# Padded candidate blocks are built in chunks of at most this many
# context elements, so a wide candidate set cannot blow up memory.
_BLOCK_ELEMENTS = 2_000_000


def softmax_policy_probabilities(contexts, theta,
                                 temperature=DEFAULT_TEMPERATURE):
    """Softmax policy probabilities for one row's candidates.

    ``contexts`` is a list of candidate context vectors and
    ``theta`` the policy weights. Strict: booleans, strings, and
    non-finite values raise instead of being coerced.
    """
    temp = _validate_temperature(temperature)
    weights = _validate_theta(theta, None)
    if not isinstance(contexts, (list, tuple)) or not contexts:
        raise ValueError("contexts must be a non-empty list")
    scores = []
    for context in contexts:
        vector = _validate_theta(context, len(weights))
        scores.append(sum(w * v for w, v in zip(weights, vector))
                      / temp)
    top = max(scores)
    exps = [math.exp(s - top) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def contextual_rows(recommendations, outcomes):
    """Adapt recommendation records plus outcomes into log rows.

    ``recommendations`` is a list of records in the engine's logged
    format (id, ts, feature_version, feature_names,
    probability_estimate.samples, candidates with problem_id,
    context, and estimated_selection_probability, and
    selected_problem_id). ``outcomes`` maps a recommendation id to
    a dict with attempt_id, reward, and outcome_ts, and optionally
    cluster_id and context_ts. Only recommendations with an outcome
    become rows; an outcome naming an unknown recommendation, or a
    duplicated recommendation id, is a caller error and raises.
    Values pass through uncoerced: malformed records become rows
    the gate refuses with named reasons, never repaired numbers.
    The context timestamp defaults to the record timestamp, when
    the candidate contexts were computed.
    """
    if not isinstance(outcomes, dict):
        raise ValueError("outcomes must map recommendation id to "
                         "an outcome dict")
    by_id = {}
    for record in recommendations:
        if not isinstance(record, dict):
            raise ValueError("recommendation records must be dicts")
        record_id = record.get("id")
        try:
            hash(record_id)
        except TypeError:
            raise ValueError(
                f"recommendation id is unhashable: "
                f"{record_id!r}") from None
        if record_id in by_id:
            raise ValueError(
                f"duplicate recommendation id {record_id!r}")
        by_id[record_id] = record
    unknown = [rid for rid in outcomes if rid not in by_id]
    if unknown:
        raise ValueError(
            f"outcomes name unknown recommendations: {unknown!r}")
    rows = []
    for record_id, outcome in outcomes.items():
        if not isinstance(outcome, dict):
            raise ValueError("each outcome must be a dict")
        record = by_id[record_id]
        estimate = record.get("probability_estimate")
        samples = (estimate.get("samples")
                   if isinstance(estimate, dict) else None)
        candidates = record.get("candidates")
        adapted = None
        if isinstance(candidates, list):
            adapted = []
            for candidate in candidates:
                if isinstance(candidate, dict):
                    adapted.append({
                        "action": candidate.get("problem_id"),
                        "context": candidate.get("context"),
                        "logging_probability": candidate.get(
                            "estimated_selection_probability"),
                    })
                else:
                    adapted.append(candidate)
        row = {
            "attempt_id": outcome.get("attempt_id"),
            "recommendation_id": record_id,
            "action": record.get("selected_problem_id"),
            "candidates": adapted,
            "reward": outcome.get("reward"),
            "context_ts": outcome.get("context_ts",
                                      record.get("ts")),
            "exposure_ts": record.get("ts"),
            "outcome_ts": outcome.get("outcome_ts"),
            "feature_version": record.get("feature_version"),
            "feature_names": record.get("feature_names"),
        }
        if samples is not None:
            row["logging_probability_samples"] = samples
        if "cluster_id" in outcome:
            row["cluster_id"] = outcome["cluster_id"]
        rows.append(row)
    return rows


def evaluate_contextual_policy(rows, theta,
                               temperature=DEFAULT_TEMPERATURE,
                               propensity_clip=(
                                   oe.DEFAULT_PROPENSITY_CLIP),
                               folds=oe.DEFAULT_FOLDS,
                               ridge_lambda=DEFAULT_RIDGE_LAMBDA,
                               reward_bounds=None):
    """Gated doubly robust value of one fixed contextual policy.

    The policy must be fixed before these rows are looked at:
    grading a policy on the rows that selected it inflates the
    value, which is what ``learn_policy``'s split exists to
    prevent. When the gate fails, no numeric value is returned.
    """
    temp = _validate_temperature(temperature)
    clip = oe._validate_clip(propensity_clip)
    _validate_folds(folds)
    lam = _validate_positive(ridge_lambda, "ridge_lambda")
    bounds = _validate_reward_bounds(reward_bounds)
    parsed, reasons, meta = _validate_rows(rows, bounds)
    weights = _validate_theta(theta, meta["dimension"])
    if not reasons and len(parsed) < MIN_SPLIT_ROWS:
        reasons.append(
            f"too few rows: n={len(parsed)} is below the "
            f"{MIN_SPLIT_ROWS} minimum")
    if not reasons and len({r["cluster"] for r in parsed}) < 2:
        reasons.append(
            "a single cluster cannot be cross-fitted or carry a "
            "cluster-robust standard error")
    if not reasons:
        reasons.extend(_policy_gate_reasons(
            parsed, weights, temp, "policy"))
    if reasons:
        return {"estimable": False, "reasons": reasons,
                "value": None, "standard_error": None, "ci95": None,
                "diagnostics": _diagnostics(parsed, meta)}
    pseudo, info = _pseudo_outcomes(parsed, weights, temp, clip,
                                    folds, lam, bounds)
    summary = _cluster_summary(pseudo, parsed)
    return {"estimable": True, "reasons": [],
            "value": summary["value"],
            "standard_error": summary["standard_error"],
            "ci95": summary["ci95"],
            "confidence_level": oe.CONFIDENCE_LEVEL,
            "propensity_clip": clip,
            "clipped_rows": info["clipped_rows"],
            "n_rows": len(parsed),
            "n_clusters": summary["n_clusters"],
            "diagnostics": _diagnostics(parsed, meta)}


def learn_policy(rows, incumbent_theta=None,
                 temperature=DEFAULT_TEMPERATURE,
                 penalty=DEFAULT_PENALTY, margin=DEFAULT_MARGIN,
                 propensity_clip=oe.DEFAULT_PROPENSITY_CLIP,
                 folds=oe.DEFAULT_FOLDS,
                 ridge_lambda=DEFAULT_RIDGE_LAMBDA,
                 reward_bounds=None,
                 weight_cap=DEFAULT_WEIGHT_CAP,
                 iterations=DEFAULT_ITERATIONS,
                 learning_rate=DEFAULT_LEARNING_RATE,
                 learn_fraction=DEFAULT_LEARN_FRACTION):
    """Learn a contextual policy and judge it on held-out rows.

    Returns the learned theta, the adoption verdict, and, only
    when the gate passes, the evaluation-split values of the
    learned and incumbent policies with their paired difference
    and cluster-robust interval. Adoption requires the interval's
    lower bound to clear ``margin``. A malformed incumbent,
    temperature, penalty, margin, clip, fold count, or optimizer
    setting is a caller error and raises; defects in the log are
    gate refusals with named reasons.
    """
    temp = _validate_temperature(temperature)
    clip = oe._validate_clip(propensity_clip)
    _validate_folds(folds)
    lam = _validate_positive(ridge_lambda, "ridge_lambda")
    bounds = _validate_reward_bounds(reward_bounds)
    if not od.is_finite_number(penalty) or penalty < 0.0:
        raise ValueError(
            f"penalty must be a finite number at least 0, "
            f"got {penalty!r}")
    if not od.is_finite_number(margin):
        raise ValueError(f"margin must be finite, got {margin!r}")
    if weight_cap is not None:
        _validate_positive(weight_cap, "weight_cap")
    if (not isinstance(iterations, int)
            or isinstance(iterations, bool) or iterations < 1):
        raise ValueError(
            f"iterations must be a positive integer, "
            f"got {iterations!r}")
    _validate_positive(learning_rate, "learning_rate")
    if (not od.is_finite_number(learn_fraction)
            or not 0.0 < learn_fraction < 1.0):
        raise ValueError(
            f"learn_fraction must lie in (0, 1), "
            f"got {learn_fraction!r}")

    parsed, reasons, meta = _validate_rows(rows, bounds)
    dimension = meta["dimension"]
    incumbent = (_validate_theta(incumbent_theta, dimension)
                 if incumbent_theta is not None
                 else [0.0] * (dimension or 0))
    result = {
        "estimable": False, "adopt": False, "reasons": reasons,
        "learned_theta": None, "incumbent_theta": incumbent,
        "temperature": temp, "penalty": float(penalty),
        "margin": float(margin), "propensity_clip": clip,
        "constant_features": meta["constant_features"],
        "feature_version": meta["feature_version"],
        "learned_policy": None, "incumbent_policy": None,
        "difference": None, "learning": None,
        "diagnostics": _diagnostics(parsed, meta),
    }
    if reasons:
        return result
    if meta["all_single_candidate"]:
        result["reasons"] = [
            "every row carries a single candidate: no policy "
            "contrast exists in the log and theta is unidentifiable"]
        return result

    learn_rows, eval_rows = _split_rows(parsed, learn_fraction)
    result["diagnostics"]["split"] = {
        "learn_rows": len(learn_rows), "eval_rows": len(eval_rows),
        "learn_clusters": len({r["cluster"] for r in learn_rows}),
        "eval_clusters": len({r["cluster"] for r in eval_rows}),
        "learn_fraction": float(learn_fraction),
    }
    split_reasons = []
    if len(learn_rows) < MIN_SPLIT_ROWS:
        split_reasons.append(
            f"learning split too thin: {len(learn_rows)} rows is "
            f"below the {MIN_SPLIT_ROWS} minimum")
    if len(eval_rows) < MIN_SPLIT_ROWS:
        split_reasons.append(
            f"evaluation split too thin: {len(eval_rows)} rows is "
            f"below the {MIN_SPLIT_ROWS} minimum")
    if len({r["cluster"] for r in learn_rows}) < 2:
        split_reasons.append(
            "learning split has a single cluster, which cannot "
            "be cross-fitted")
    eval_clusters = len({r["cluster"] for r in eval_rows})
    if eval_clusters < MIN_EVAL_CLUSTERS:
        split_reasons.append(
            f"evaluation split has {eval_clusters} clusters, below "
            f"the {MIN_EVAL_CLUSTERS} minimum for a cluster-robust "
            f"interval: a single learner's log cannot produce an "
            f"honest split-sample verdict")
    if split_reasons:
        result["reasons"] = split_reasons
        return result

    learned, learning = _learn_theta(
        learn_rows, incumbent, temp, float(penalty), weight_cap,
        iterations, float(learning_rate), folds, lam, bounds,
        meta["constant_feature_indices"])
    result["learned_theta"] = learned
    result["learning"] = learning

    gate_reasons = _policy_gate_reasons(
        eval_rows, learned, temp, "learned policy")
    gate_reasons += _policy_gate_reasons(
        eval_rows, incumbent, temp, "incumbent policy")
    if gate_reasons:
        result["reasons"] = gate_reasons
        return result

    learned_pseudo, learned_info = _pseudo_outcomes(
        eval_rows, learned, temp, clip, folds, lam, bounds)
    incumbent_pseudo, incumbent_info = _pseudo_outcomes(
        eval_rows, incumbent, temp, clip, folds, lam, bounds)
    learned_summary = _cluster_summary(learned_pseudo, eval_rows)
    incumbent_summary = _cluster_summary(incumbent_pseudo, eval_rows)
    diff_summary = _cluster_summary(
        learned_pseudo - incumbent_pseudo, eval_rows)
    if diff_summary["standard_error"] is None:
        result["reasons"] = [
            "evaluation difference has no estimable standard "
            "error, so no adoption verdict is possible"]
        return result

    def policy_result(summary, info):
        return {"value": summary["value"],
                "standard_error": summary["standard_error"],
                "ci95": summary["ci95"],
                "confidence_level": oe.CONFIDENCE_LEVEL,
                "clipped_rows": info["clipped_rows"],
                "n_rows": len(eval_rows),
                "n_clusters": summary["n_clusters"]}

    result["estimable"] = True
    result["reasons"] = []
    result["learned_policy"] = policy_result(learned_summary,
                                             learned_info)
    result["incumbent_policy"] = policy_result(incumbent_summary,
                                               incumbent_info)
    result["difference"] = {
        "value": diff_summary["value"],
        "standard_error": diff_summary["standard_error"],
        "ci95": diff_summary["ci95"],
        "confidence_level": oe.CONFIDENCE_LEVEL,
        "margin": float(margin),
        "n_rows": len(eval_rows),
        "n_clusters": diff_summary["n_clusters"],
    }
    result["adopt"] = diff_summary["ci95"][0] > margin
    if not result["adopt"]:
        result["reasons"] = [
            "held-out difference interval does not clear the "
            f"margin: lower bound {diff_summary['ci95'][0]:.4f} "
            f"against margin {float(margin):.4f}, so the incumbent "
            f"stays"]
    return result


# --- caller argument validation -------------------------------------


def _validate_temperature(temperature):
    if not od.is_finite_number(temperature) or temperature <= 0.0:
        raise ValueError(
            f"temperature must be a finite number above 0, "
            f"got {temperature!r}")
    return float(temperature)


def _validate_positive(value, name):
    if not od.is_finite_number(value) or value <= 0.0:
        raise ValueError(
            f"{name} must be a finite number above 0, got {value!r}")
    return float(value)


def _validate_folds(folds):
    if (not isinstance(folds, int) or isinstance(folds, bool)
            or folds < 2):
        raise ValueError(
            f"folds must be an integer of at least 2, got {folds!r}")


def _validate_reward_bounds(reward_bounds):
    if reward_bounds is None:
        return None
    if (not isinstance(reward_bounds, (list, tuple))
            or len(reward_bounds) != 2
            or not all(od.is_finite_number(v)
                       for v in reward_bounds)
            or not reward_bounds[0] < reward_bounds[1]):
        raise ValueError(
            f"reward_bounds must be a (low, high) pair of finite "
            f"numbers with low below high, got {reward_bounds!r}")
    return float(reward_bounds[0]), float(reward_bounds[1])


def _validate_theta(theta, dimension):
    if not isinstance(theta, (list, tuple)) or not theta:
        raise ValueError("theta must be a non-empty list of numbers")
    if dimension is not None and len(theta) != dimension:
        raise ValueError(
            f"theta has {len(theta)} components but the logged "
            f"contexts have dimension {dimension}")
    weights = []
    for value in theta:
        if not od.is_finite_number(value):
            raise ValueError(
                f"theta components must be finite numbers, "
                f"got {value!r}")
        weights.append(float(value))
    return weights


# --- log validation ---------------------------------------------------


def _validate_rows(rows, reward_bounds):
    """Strictly validate contextual log rows, collecting defects.

    Returns (parsed, reasons, meta). Parsed rows carry numpy
    candidate contexts; when any defect is found the reasons name
    it and callers must not estimate. Nothing is coerced.
    """
    rows = list(rows)
    defects = {}

    def flag(category):
        defects[category] = defects.get(category, 0) + 1

    parsed = []
    attempt_ids = set()
    recommendation_ids = set()
    dimension = None
    feature_version = None
    version_presence = set()
    feature_names = None
    names_presence = set()
    cluster_presence = set()
    for row in rows:
        if not isinstance(row, dict):
            flag("row is not a dict")
            continue
        attempt_id = row.get("attempt_id")
        if attempt_id is None or isinstance(attempt_id, bool):
            flag("missing attempt_id")
            attempt_id = None
        else:
            try:
                duplicate = attempt_id in attempt_ids
            except TypeError:
                flag("unhashable attempt_id")
                attempt_id = None
            else:
                if duplicate:
                    flag("duplicate attempt_id")
                attempt_ids.add(attempt_id)
        recommendation_id = row.get("recommendation_id")
        if recommendation_id is not None:
            try:
                duplicate = recommendation_id in recommendation_ids
            except TypeError:
                flag("unhashable recommendation_id")
            else:
                if duplicate:
                    flag("duplicate recommendation_id")
                recommendation_ids.add(recommendation_id)
        cluster_presence.add("cluster_id" in row)
        cluster_id = row.get("cluster_id")
        if "cluster_id" in row:
            if cluster_id is None or isinstance(cluster_id, bool):
                flag("missing cluster_id")
            else:
                try:
                    hash(cluster_id)
                except TypeError:
                    flag("unhashable cluster_id")
        reward = row.get("reward")
        if not od.is_finite_number(reward):
            flag("reward is not a finite number")
            reward = None
        elif reward_bounds is not None and not (
                reward_bounds[0] <= reward <= reward_bounds[1]):
            flag("reward outside the declared bounds")
        stamps = {}
        for field in ("context_ts", "exposure_ts", "outcome_ts"):
            stamp = row.get(field)
            if not od.is_finite_number(stamp):
                flag(f"{field} is not a finite number")
                stamp = None
            stamps[field] = stamp
        if None not in stamps.values():
            if stamps["context_ts"] > stamps["exposure_ts"]:
                flag("context timestamped after exposure "
                     "(leakage)")
            if stamps["outcome_ts"] < stamps["exposure_ts"]:
                flag("outcome timestamped before exposure "
                     "(leakage)")
        version = row.get("feature_version")
        version_presence.add(version is not None)
        if version is not None and not isinstance(version, str):
            flag("feature_version is not a string")
            version = None
        if feature_version is None:
            feature_version = version
        elif version != feature_version:
            flag("mixed feature versions: one theta cannot span "
                 "two context layouts")
        names = row.get("feature_names")
        names_presence.add(names is not None)
        if names is not None:
            if (not isinstance(names, (list, tuple))
                    or not all(isinstance(n, str) for n in names)):
                flag("feature_names is not a list of strings")
                names = None
            else:
                names = list(names)
        if feature_names is None:
            feature_names = names
        elif names != feature_names:
            flag("mixed feature names: one theta cannot span two "
                 "context layouts")
        candidates = row.get("candidates")
        contexts = []
        propensities = []
        actions = []
        if not isinstance(candidates, list) or not candidates:
            flag("candidates is not a non-empty list")
            candidates = []
        seen_actions = set()
        for candidate in candidates:
            if not isinstance(candidate, dict):
                flag("candidate is not a dict")
                continue
            action = candidate.get("action")
            if not od._is_valid_action(action):
                flag("candidate action is missing or invalid")
                continue
            if action in seen_actions:
                flag("duplicate candidate action within a row")
                continue
            seen_actions.add(action)
            context = candidate.get("context")
            if (not isinstance(context, (list, tuple))
                    or not context
                    or not all(od.is_finite_number(v)
                               for v in context)):
                flag("candidate context is not a non-empty list "
                     "of finite numbers")
                continue
            if dimension is None:
                dimension = len(context)
            elif len(context) != dimension:
                flag("candidate context dimension disagrees with "
                     "the rest of the log")
                continue
            mu = candidate.get("logging_probability")
            if (not od.is_finite_number(mu)
                    or mu <= 0.0 or mu > 1.0):
                flag("candidate logging propensity outside (0, 1]: "
                     "a softmax policy picks every candidate with "
                     "positive probability, so zero logging mass "
                     "is zero support")
                continue
            actions.append(action)
            contexts.append([float(v) for v in context])
            propensities.append(float(mu))
        if candidates and len(actions) == len(candidates):
            if abs(sum(propensities) - 1.0) > CANDIDATE_SUM_TOLERANCE:
                flag("candidate logging propensities do not sum "
                     "to 1")
        action = row.get("action")
        chosen = None
        if not od._is_valid_action(action):
            flag("missing or invalid action")
        elif action in actions:
            chosen = actions.index(action)
        else:
            flag("chosen action is not among the candidates")
        # Propensity Monte Carlo error for the chosen candidate,
        # under the same rules as the context-free gate.
        mu = propensities[chosen] if chosen is not None else None
        se = row.get("logging_probability_se")
        if se is not None and (not od.is_finite_number(se)
                               or se < 0.0 or se > 0.5):
            flag("logging propensity standard error outside "
                 "[0, 0.5]")
            se = None
        samples = row.get("logging_probability_samples")
        if samples is not None and not (
                isinstance(samples, int)
                and not isinstance(samples, bool) and samples > 0):
            flag("logging propensity sample count is not a "
                 "positive integer")
            samples = None
        if (se is not None and samples is not None
                and mu is not None):
            floor = 2.0 / (samples + 2.0)
            if floor < mu < 1.0 - floor:
                plug_in = math.sqrt(mu * (1.0 - mu) / samples)
                if se < 0.5 * plug_in:
                    flag("logging propensity standard error "
                         "inconsistent with its sample count")
        mc_se = None
        if se is not None:
            mc_se = float(se)
        elif samples is not None:
            mc_se = 0.5 / math.sqrt(samples)
        if mu is not None:
            if mc_se is None:
                flag("propensity Monte Carlo error uncheckable: "
                     "neither a recorded standard error nor a "
                     "sample count is present")
            elif mc_se / mu > od.MAX_MC_REL_ERROR:
                flag("propensity Monte Carlo error too large "
                     "relative to the propensity")
        if (attempt_id is not None and chosen is not None
                and reward is not None and contexts):
            parsed.append({
                "attempt_id": attempt_id,
                "cluster": (cluster_id if "cluster_id" in row
                            else attempt_id),
                "contexts": np.asarray(contexts, dtype=float),
                "propensities": np.asarray(propensities,
                                           dtype=float),
                "chosen": chosen,
                "mu": float(mu),
                "reward": float(reward),
            })
    if len(cluster_presence) > 1:
        flag("cluster_id present on some rows but not others: "
             "clusters cannot be half-declared")
    if len(version_presence) > 1:
        flag("feature_version present on some rows but not "
             "others: the context layout of the unlabeled rows "
             "cannot be verified")
    if len(names_presence) > 1:
        flag("feature_names present on some rows but not others: "
             "the context layout of the unlabeled rows cannot be "
             "verified")
    if feature_names is not None and dimension is not None \
            and len(feature_names) != dimension:
        flag("feature_names length disagrees with the context "
             "dimension")
    reasons = [
        f"invalid rows: {defects[category]} rows carry a defect "
        f"({category}); nothing is coerced or repaired"
        for category in sorted(defects)
    ]
    if not rows:
        reasons.append(
            "no logged rows: the policy value is undefined, "
            "not zero")
    constant_indices = []
    if parsed and dimension:
        for j in range(dimension):
            if all(float(row["contexts"][:, j].max()
                         - row["contexts"][:, j].min())
                   <= CONSTANT_FEATURE_TOLERANCE
                   for row in parsed):
                constant_indices.append(j)
    constant_features = [
        feature_names[j]
        if feature_names and j < len(feature_names) else j
        for j in constant_indices
    ]
    meta = {
        "dimension": dimension,
        "feature_version": feature_version,
        "feature_names": feature_names,
        "constant_feature_indices": constant_indices,
        "constant_features": constant_features,
        "all_single_candidate": bool(parsed) and all(
            len(row["propensities"]) == 1 for row in parsed),
        "n_rows": len(rows),
    }
    return parsed, reasons, meta


def _diagnostics(parsed, meta):
    return {
        "n_rows": meta["n_rows"],
        "parsed_rows": len(parsed),
        "dimension": meta["dimension"],
        "feature_version": meta["feature_version"],
        "constant_features": meta["constant_features"],
        "n_clusters": len({row["cluster"] for row in parsed}),
    }


def _policy_gate_reasons(parsed, theta, temperature, label):
    """Support and weight diagnostics for one policy on these rows.

    The potential weight pi(a | x) / mu(a | x) is checked over
    every candidate, not only the chosen one: a policy that puts
    mass where the logging policy almost never goes is not
    identified even when the sample happened not to realize the
    explosive weight.
    """
    reasons = []
    max_potential = 0.0
    weights = []
    for row in parsed:
        pi = _softmax(row["contexts"], theta, temperature)
        potential = pi / row["propensities"]
        max_potential = max(max_potential, float(potential.max()))
        weights.append(float(potential[row["chosen"]]))
    if max_potential > od.MAX_WEIGHT:
        reasons.append(
            f"{label} puts probability where the log has almost "
            f"no support: potential importance weight "
            f"{max_potential:.1f} exceeds the hard cap "
            f"{od.MAX_WEIGHT}")
    weights = np.asarray(weights)
    sum_w2 = float((weights ** 2).sum())
    ess = float(weights.sum() ** 2 / sum_w2) if sum_w2 > 0 else 0.0
    ess_fraction = ess / len(parsed) if parsed else 0.0
    if ess_fraction < od.MIN_ESS_FRACTION:
        reasons.append(
            f"{label} effective sample size collapsed: ESS "
            f"{ess:.1f} is {ess_fraction:.3f} of n={len(parsed)}, "
            f"below the {od.MIN_ESS_FRACTION} minimum")
    return reasons


def _softmax(contexts, theta, temperature):
    scores = contexts @ np.asarray(theta, dtype=float) / temperature
    if not np.all(np.isfinite(scores)):
        raise ValueError(
            "policy scores overflowed to non-finite values: theta "
            "and the logged contexts are too large in combination")
    scores = scores - scores.max()
    exps = np.exp(scores)
    return exps / exps.sum()


def _split_rows(parsed, learn_fraction):
    """Deterministic cluster-level split, stable under row order."""
    learn, evaluate = [], []
    for row in parsed:
        digest = hashlib.sha256(
            str(row["cluster"]).encode("utf-8")).digest()
        unit = int.from_bytes(digest[:8], "big") / 2 ** 64
        (learn if unit < learn_fraction else evaluate).append(row)
    return learn, evaluate


def _fold_assignment(parsed, folds):
    """Cluster-level folds by hash, hash-rank fallback if empty."""
    clusters = sorted({row["cluster"] for row in parsed}, key=str)
    folds = min(folds, len(clusters))
    digests = {}
    for cluster in clusters:
        digest = hashlib.sha256(
            str(cluster).encode("utf-8")).digest()
        digests[cluster] = int.from_bytes(digest[:8], "big")
    assignment = {c: digests[c] % folds for c in clusters}
    if len(set(assignment.values())) < folds:
        ranked = sorted(clusters, key=lambda c: digests[c])
        assignment = {c: rank % folds
                      for rank, c in enumerate(ranked)}
    return [assignment[row["cluster"]] for row in parsed], folds


def _ridge_weights(rows, lam):
    """Ridge reward model on chosen contexts, with an intercept.

    The intercept carries a negligible penalty so the system stays
    positive definite even when a context feature is itself a
    constant bias column duplicating the intercept.
    """
    design = np.asarray(
        [[1.0] + list(row["contexts"][row["chosen"]])
         for row in rows], dtype=float)
    rewards = np.asarray([row["reward"] for row in rows],
                         dtype=float)
    penalty = np.diag([1e-8] + [lam] * (design.shape[1] - 1))
    try:
        weights = np.linalg.solve(design.T @ design + penalty,
                                  design.T @ rewards)
    except np.linalg.LinAlgError:
        raise ValueError(
            "reward model could not be fitted: the logged "
            "contexts are numerically singular") from None
    if not np.all(np.isfinite(weights)):
        raise ValueError(
            "reward model overflowed to non-finite weights: the "
            "logged contexts and rewards are too large to fit in "
            "double precision")
    return weights


def _crossfit_q(parsed, folds, lam, reward_bounds):
    """Out-of-fold reward predictions for every candidate."""
    assignment, folds = _fold_assignment(parsed, folds)
    predictions = [None] * len(parsed)
    for fold in range(folds):
        train = [row for row, f in zip(parsed, assignment)
                 if f != fold]
        weights = _ridge_weights(train, lam)
        for index, row in enumerate(parsed):
            if assignment[index] != fold:
                continue
            design = np.hstack([
                np.ones((len(row["propensities"]), 1)),
                row["contexts"]])
            q = design @ weights
            if reward_bounds is not None:
                q = np.clip(q, reward_bounds[0], reward_bounds[1])
            predictions[index] = q
    return predictions


def _pseudo_outcomes(parsed, theta, temperature, clip, folds, lam,
                     reward_bounds):
    predictions = _crossfit_q(parsed, folds, lam, reward_bounds)
    pseudo = np.empty(len(parsed))
    clipped = 0
    for index, row in enumerate(parsed):
        pi = _softmax(row["contexts"], theta, temperature)
        q = predictions[index]
        mu = row["mu"]
        if clip is not None and mu < clip:
            clipped += 1
            mu = clip
        pseudo[index] = (
            float(pi @ q)
            + float(pi[row["chosen"]]) / mu
            * (row["reward"] - float(q[row["chosen"]])))
    if not np.all(np.isfinite(pseudo)):
        raise ValueError(
            "pseudo-outcomes overflowed to non-finite values: the "
            "logged rewards and importance weights are too large "
            "to average in double precision")
    return pseudo, {"clipped_rows": clipped}


def _cluster_summary(values, parsed):
    """Mean with a cluster-robust standard error and interval."""
    n = len(values)
    value = float(values.mean())
    residuals = values - value
    cluster_sums = {}
    for residual, row in zip(residuals, parsed):
        cluster_sums[row["cluster"]] = (
            cluster_sums.get(row["cluster"], 0.0) + float(residual))
    groups = len(cluster_sums)
    if groups < 2:
        return {"value": value, "standard_error": None,
                "ci95": None, "n_clusters": groups}
    variance = (groups / (groups - 1.0)
                * sum(s * s for s in cluster_sums.values())
                / (n * n))
    se = math.sqrt(variance)
    if not (math.isfinite(value) and math.isfinite(se)):
        raise ValueError(
            "estimate overflowed to a non-finite value: the logged "
            "rewards and importance weights are too large to "
            "average in double precision")
    half = oe.CI_Z * se
    return {"value": value, "standard_error": se,
            "ci95": [value - half, value + half],
            "n_clusters": groups}


# --- learning ---------------------------------------------------------


def _blocks(parsed, predictions):
    """Padded candidate blocks for vectorized objective evaluation."""
    dimension = parsed[0]["contexts"].shape[1]
    blocks = []
    start = 0
    while start < len(parsed):
        widest = 0
        end = start
        while end < len(parsed):
            widest = max(widest, len(parsed[end]["propensities"]))
            if (end - start + 1) * widest * dimension \
                    > _BLOCK_ELEMENTS and end > start:
                break
            end += 1
        rows = parsed[start:end]
        width = max(len(row["propensities"]) for row in rows)
        contexts = np.zeros((len(rows), width, dimension))
        q = np.zeros((len(rows), width))
        mask = np.zeros((len(rows), width), dtype=bool)
        for i, row in enumerate(rows):
            k = len(row["propensities"])
            contexts[i, :k] = row["contexts"]
            q[i, :k] = predictions[start + i]
            mask[i, :k] = True
        blocks.append({
            "contexts": contexts, "q": q, "mask": mask,
            "chosen": np.asarray([r["chosen"] for r in rows]),
            "mu": np.asarray([r["mu"] for r in rows]),
            "reward": np.asarray([r["reward"] for r in rows]),
        })
        start = end
    return blocks


def _objective_gradient(theta, blocks, n_rows, incumbent,
                        temperature, penalty, weight_cap,
                        free_mask):
    """Penalized DR objective and its gradient at theta."""
    theta = np.asarray(theta, dtype=float)
    objective = 0.0
    gradient = np.zeros_like(theta)
    capped = 0
    for block in blocks:
        contexts = block["contexts"]
        q = block["q"]
        scores = contexts @ theta / temperature
        if not np.all(np.isfinite(scores[block["mask"]])):
            raise ValueError(
                "policy scores overflowed to non-finite values: theta "
                "and the logged contexts are too large in combination")
        scores = np.where(block["mask"], scores, -np.inf)
        scores = scores - scores.max(axis=1, keepdims=True)
        exps = np.where(block["mask"], np.exp(scores), 0.0)
        pi = exps / exps.sum(axis=1, keepdims=True)
        expected_q = (pi * q).sum(axis=1)
        expected_x = np.matmul(pi[:, None, :], contexts)[:, 0, :]
        objective += float(expected_q.sum())
        gradient += (
            ((pi * (q - expected_q[:, None]))[:, :, None]
             * contexts).sum(axis=(0, 1)) / temperature)
        index = np.arange(len(block["reward"]))
        ratio = pi[index, block["chosen"]] / block["mu"]
        if weight_cap is not None:
            capped += int((ratio > weight_cap).sum())
            effective = np.minimum(ratio, weight_cap)
            derivative_ratio = np.where(ratio > weight_cap, 0.0,
                                        ratio)
        else:
            effective = ratio
            derivative_ratio = ratio
        residual = block["reward"] - q[index, block["chosen"]]
        objective += float((effective * residual).sum())
        gradient += (
            ((derivative_ratio * residual / temperature)[:, None]
             * (contexts[index, block["chosen"]] - expected_x)
             ).sum(axis=0))
    objective /= n_rows
    gradient /= n_rows
    deviation = (theta - incumbent) * free_mask
    objective -= 0.5 * penalty * float(deviation @ deviation)
    gradient -= penalty * deviation
    gradient = gradient * free_mask
    return objective, gradient, capped / n_rows


def _learn_theta(learn_rows, incumbent, temperature, penalty,
                 weight_cap, iterations, learning_rate, folds, lam,
                 reward_bounds, constant_indices):
    dimension = len(incumbent)
    free_mask = np.ones(dimension)
    for j in constant_indices:
        free_mask[j] = 0.0
    predictions = _crossfit_q(learn_rows, folds, lam, reward_bounds)
    blocks = _blocks(learn_rows, predictions)
    incumbent_array = np.asarray(incumbent, dtype=float)
    ridge = _ridge_weights(learn_rows, lam)[1:] * temperature
    ridge = incumbent_array + (ridge - incumbent_array) * free_mask
    starts = [incumbent_array.copy()]
    if float(np.abs(ridge - incumbent_array).max()) > 1e-12:
        starts.append(ridge)
    best = None
    for start in starts:
        theta = start.copy()
        first_moment = np.zeros(dimension)
        second_moment = np.zeros(dimension)
        objective, gradient, capped = _objective_gradient(
            theta, blocks, len(learn_rows), incumbent_array,
            temperature, penalty, weight_cap, free_mask)
        start_best = (objective, theta.copy(), gradient.copy(),
                      capped)
        for step in range(1, iterations + 1):
            first_moment = 0.9 * first_moment + 0.1 * gradient
            second_moment = (0.999 * second_moment
                             + 0.001 * gradient ** 2)
            corrected_first = first_moment / (1.0 - 0.9 ** step)
            corrected_second = second_moment / (1.0 - 0.999 ** step)
            theta = theta + (learning_rate * corrected_first
                             / (np.sqrt(corrected_second) + 1e-8)
                             * free_mask)
            if not np.all(np.isfinite(theta)):
                break
            objective, gradient, capped = _objective_gradient(
                theta, blocks, len(learn_rows), incumbent_array,
                temperature, penalty, weight_cap, free_mask)
            if not math.isfinite(objective):
                break
            if objective > start_best[0]:
                start_best = (objective, theta.copy(),
                              gradient.copy(), capped)
        if best is None or start_best[0] > best[0]:
            best = start_best
    objective, theta, gradient, capped = best
    learning = {
        "objective": objective,
        "objective_note": (
            "penalized cross-fitted doubly robust objective on "
            "the learning split; it selected theta and is not "
            "evidence of improvement"),
        "gradient_norm": float(np.linalg.norm(gradient)),
        "capped_row_fraction": capped,
        "weight_cap": weight_cap,
        "starts": len(starts),
        "iterations": iterations,
        "n_learn_rows": len(learn_rows),
    }
    return [float(v) for v in theta], learning
