"""Gated off-policy estimators (GB19).

These estimators run only after
``grindbandit.research.ope_diagnostics.diagnose`` passes every
check. ``estimate`` refuses first and computes second: when the
diagnostics fail it returns no numeric policy value at all, so a
refusal can never be mistaken for a lift.

Estimators, all for the value of a context-free target policy
under logged data from a logging policy with known propensities:

- IPS: mean of (pi/mu) * reward, with the sample standard error of
  the weighted terms.
- SNIPS (self-normalized IPS): sum of (pi/mu) * reward divided by
  the sum of (pi/mu), with a linearization (delta-method) standard
  error.
- Direct method: the target-policy average of the per-action
  empirical mean reward, with a conditional standard error from
  the per-action reward variances. A target action with no logged
  rows is an error, never a silent zero; a target action with one
  logged row leaves the standard error unavailable (reported as
  None) instead of fabricating one.
- Doubly robust, cross-fitted: the per-action mean-reward model
  is fitted out of fold (5 folds by default, assigned by a stable
  hash of the attempt id, so the split is deterministic and does
  not depend on row order), and the value is the mean of the
  pseudo-outcomes sum_a pi(a) q(a) + (pi/mu) (reward - q(action))
  with q always fitted without the row it scores. Cross-fitting
  matters here: with the model fitted on the same rows and a
  propensity constant within each action, the correction sums to
  exactly zero action by action and the old in-sample estimator
  collapsed to the direct method while reporting the correction
  terms' standard error, which is not the direct method's
  standard error. The pseudo-outcome standard error is the sample
  standard error of the pseudo-outcomes. When a target action is
  unseen in a training fold its model value falls back to the
  training folds' overall mean reward, and the number of such
  fallbacks is reported.

Every estimator reports a 95 percent normal confidence interval
(value plus or minus 1.959964 standard errors) alongside the
prespecified 3-standard-error Monte Carlo bound used by the gate
tests. The interval is a large-sample interval; at the 30-row
gate minimum it is approximate, and it is labeled as such by
construction rather than dressed up as exact.

Propensity clipping is declared, not hidden: by default every
logging propensity is floored at ``DEFAULT_PROPENSITY_CLIP``
(0.01) before weighting, each result reports the floor and how
many rows were clipped, and ``propensity_clip=None`` disables
clipping explicitly. Clipping trades a small bias for variance
when it binds, so a clipped estimate is labeled by its clipped
row count; clipping never rescues a log past the diagnostics
gate, which judges the unclipped weights.

Strict validation: the direct estimator functions raise
``ValueError`` on empty input, non-dict rows, boolean or string
or non-finite rewards, propensities outside (0, 1], target
probabilities outside [0, 1], a target policy that does not sum
to 1, or a row whose target probability disagrees with the
policy. Nothing is coerced and no empty input returns a
fabricated zero. ``estimate`` raises only for a malformed policy
or clipping/fold arguments (caller errors); defects in the log
itself become gate refusals with named reasons.

Sensitivity: the IPS value recomputed with importance weights
trimmed at their 95th percentile, reported alongside the shift
from the untrimmed value, so a reader can see how much the
estimate depends on the largest weights. The trim cap is
data-dependent, so the sensitivity interval is descriptive only.

Scope limits, stated plainly: the direct model is a per-action
mean with no context, adequate for the synthetic gate and not a
production reward model; no claim is made that it transfers to
real practice data. The target policy is one context-free
distribution over actions; the contextual policy class, learned
and judged on split samples, lives in
``grindbandit.research.ope_policy_learning``. When the logging
propensity varies within an action the logging policy depended
on context: IPS and doubly robust remain identified for the
context-free target, but the direct method then estimates a
target-weighted average of observed action means rather than
the policy value, and its result labels the estimand instead of
letting the number pass as a policy value. The estimators never
see real practice data here: the scripted demo history holds 30
attempts and no delayed quizzes, so nothing real is
identifiable, and these functions are validated on synthetic
logged data with a known expected reward instead.
"""

from __future__ import annotations

import hashlib
import math

from grindbandit.research import ope_diagnostics as od

# Prespecified Monte Carlo uncertainty bound, in estimator standard
# errors, used by the gate tests. Set before any estimate is looked
# at; it is not tuned to the data.
Z_BOUND = 3.0

# Normal quantile for the reported 95 percent confidence interval.
CI_Z = 1.959963984540054
CONFIDENCE_LEVEL = 0.95

# Declared propensity floor: logging propensities below this are
# raised to it before weighting, and the clipped row count is
# reported with every estimate. Pass propensity_clip=None to
# disable clipping explicitly.
DEFAULT_PROPENSITY_CLIP = 0.01

# Cross-fitting folds for the doubly robust direct model.
DEFAULT_FOLDS = 5

# Trimming percentile for the sensitivity analysis.
TRIM_PERCENTILE = 95


def _mean_and_se(terms):
    """Mean and sample standard error of a list of terms.

    A single term has no estimable variance: its standard error is
    None, never 0.0. Reporting zero would dress one observation up
    as certainty with a zero-width interval.
    """
    n = len(terms)
    if n == 0:
        raise ValueError("no terms to average")
    mean = sum(terms) / n
    if n == 1:
        return mean, None
    var = sum((t - mean) ** 2 for t in terms) / (n - 1)
    return mean, math.sqrt(var / n)


def _percentile(sorted_values, pct):
    if not sorted_values:
        return 0.0
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return float(sorted_values[low])
    frac = rank - low
    return float(sorted_values[low] * (1.0 - frac)
                 + sorted_values[high] * frac)


def _validate_clip(propensity_clip):
    if propensity_clip is None:
        return None
    if (not od.is_finite_number(propensity_clip)
            or propensity_clip <= 0.0 or propensity_clip > 1.0):
        raise ValueError(
            "propensity_clip must be None or a finite number in "
            f"(0, 1], got {propensity_clip!r}")
    return float(propensity_clip)


def _checked_rows(rows, target_probabilities=None,
                  require_attempt_id=False):
    """Validate logged rows strictly, or raise ValueError.

    Returns a list of (action, mu, pi, reward, attempt_id) tuples
    of plain floats. Booleans, numeric strings, NaN, infinities,
    propensities outside (0, 1], rows whose target probability
    disagrees with the supplied policy, and duplicate attempt ids
    are rejected, never coerced. A duplicated row would otherwise
    inflate the sample and shrink every standard error, and in the
    cross-fitted estimator it could land on both sides of a fold.
    With ``require_attempt_id`` every row must carry an attempt id,
    because the fold assignment hashes it: a row without one would
    be folded by position, so reordering the log would silently
    change the estimate.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("no logged rows: the policy value is "
                         "undefined, not zero")
    checked = []
    seen_attempt_ids = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"row {index} is not a dict")
        action = row.get("action")
        if action is None or isinstance(action, bool):
            raise ValueError(f"row {index} has no valid action")
        try:
            hash(action)
        except TypeError:
            raise ValueError(
                f"row {index} action is unhashable") from None
        mu = row.get("logging_probability")
        if (not od.is_finite_number(mu)
                or mu <= 0.0 or mu > 1.0):
            raise ValueError(
                f"row {index} logging propensity must lie in "
                f"(0, 1], got {mu!r}")
        pi = row.get("target_probability")
        if (not od.is_finite_number(pi)
                or pi < 0.0 or pi > 1.0):
            raise ValueError(
                f"row {index} target probability must lie in "
                f"[0, 1], got {pi!r}")
        if target_probabilities is not None:
            policy_pi = target_probabilities.get(action, 0.0)
            if abs(pi - policy_pi) > od.PROBABILITY_TOLERANCE:
                raise ValueError(
                    f"row {index} target probability {pi!r} "
                    f"disagrees with the target policy value "
                    f"{policy_pi!r} for action {action!r}")
        reward = row.get("reward")
        if not od.is_finite_number(reward):
            raise ValueError(
                f"row {index} reward must be a finite number, "
                f"got {reward!r}")
        attempt_id = row.get("attempt_id")
        if attempt_id is None or isinstance(attempt_id, bool):
            if require_attempt_id:
                raise ValueError(
                    f"row {index} has no attempt_id: cross-fitting "
                    f"folds hash the attempt id, and folding by row "
                    f"position would make the estimate depend on "
                    f"row order")
            attempt_id = None
        else:
            try:
                duplicate = attempt_id in seen_attempt_ids
            except TypeError:
                raise ValueError(
                    f"row {index} attempt_id is unhashable") from None
            if duplicate:
                raise ValueError(
                    f"row {index} duplicates attempt_id "
                    f"{attempt_id!r}: a duplicated row inflates the "
                    f"sample and shrinks every standard error")
            seen_attempt_ids.add(attempt_id)
        checked.append((action, float(mu), float(pi),
                        float(reward), attempt_id))
    return checked


def _weights(checked, propensity_clip):
    """Importance weights under the declared propensity floor."""
    weights = []
    clipped = 0
    for _action, mu, pi, _reward, _attempt in checked:
        if propensity_clip is not None and mu < propensity_clip:
            clipped += 1
            mu = propensity_clip
        weights.append(pi / mu)
    return weights, clipped


def _summarize(value, se, propensity_clip, clipped_rows, n_rows):
    # Finite inputs can still overflow in the weighting (a reward
    # near 1e308 times a large weight). An infinite value or a NaN
    # interval must surface as an error, never as a result.
    if not math.isfinite(value) or (se is not None
                                     and not math.isfinite(se)):
        raise ValueError(
            "estimate overflowed to a non-finite value: the logged "
            "rewards and importance weights are too large to "
            "average in double precision")
    if se is None:
        return {"value": value, "standard_error": None,
                "mc_bound": None, "ci95": None,
                "confidence_level": CONFIDENCE_LEVEL,
                "propensity_clip": propensity_clip,
                "clipped_rows": clipped_rows, "n_rows": n_rows}
    half = CI_Z * se
    return {"value": value, "standard_error": se,
            "mc_bound": Z_BOUND * se,
            "ci95": [value - half, value + half],
            "confidence_level": CONFIDENCE_LEVEL,
            "propensity_clip": propensity_clip,
            "clipped_rows": clipped_rows, "n_rows": n_rows}


def ips(rows, target_probabilities=None,
        propensity_clip=DEFAULT_PROPENSITY_CLIP):
    """Inverse propensity scoring estimate, SE, and 95 percent CI."""
    clip = _validate_clip(propensity_clip)
    policy = (od.validate_target_probabilities(target_probabilities)
              if target_probabilities is not None else None)
    return _ips_checked(_checked_rows(rows, policy), clip)


def _ips_checked(checked, clip):
    weights, clipped = _weights(checked, clip)
    terms = [w * reward
             for w, (_a, _mu, _pi, reward, _att)
             in zip(weights, checked)]
    value, se = _mean_and_se(terms)
    return _summarize(value, se, clip, clipped, len(checked))


def snips(rows, target_probabilities=None,
          propensity_clip=DEFAULT_PROPENSITY_CLIP):
    """Self-normalized IPS estimate with linearization SE and CI."""
    clip = _validate_clip(propensity_clip)
    policy = (od.validate_target_probabilities(target_probabilities)
              if target_probabilities is not None else None)
    return _snips_checked(_checked_rows(rows, policy), clip)


def _snips_checked(checked, clip):
    weights, clipped = _weights(checked, clip)
    n = len(weights)
    sum_w = sum(weights)
    if sum_w == 0.0:
        raise ValueError(
            "target policy puts zero probability on every logged "
            "action: the self-normalized value is undefined, "
            "not zero")
    value = sum(w * reward
                for w, (_a, _mu, _pi, reward, _att)
                in zip(weights, checked)) / sum_w
    mean_w = sum_w / n
    residuals = [w * reward - value * w
                 for w, (_a, _mu, _pi, reward, _att)
                 in zip(weights, checked)]
    _, se_resid = _mean_and_se(residuals)
    se = se_resid / mean_w if se_resid is not None else None
    return _summarize(value, se, clip, clipped, n)


def _per_action_stats(checked):
    totals = {}
    counts = {}
    for action, _mu, _pi, reward, _att in checked:
        totals[action] = totals.get(action, 0.0) + reward
        counts[action] = counts.get(action, 0) + 1
    means = {a: totals[a] / counts[a] for a in totals}
    variances = {}
    for action, _mu, _pi, reward, _att in checked:
        variances[action] = (variances.get(action, 0.0)
                             + (reward - means[action]) ** 2)
    for action in variances:
        count = counts[action]
        variances[action] = (variances[action] / (count - 1)
                             if count > 1 else None)
    return means, counts, variances


def direct_method(rows, target_probabilities):
    """Direct-method estimate from per-action mean rewards.

    The standard error is conditional on the logged action
    counts: sqrt(sum_a pi(a)^2 s_a^2 / n_a). A target action
    with no logged rows raises; a target action with a single
    logged row has no estimable reward variance, so the standard
    error and interval are reported as None rather than invented.
    The direct method uses no propensities, so its declared
    propensity clip is None and its clipped row count is 0.
    """
    policy = od.validate_target_probabilities(target_probabilities)
    return _direct_checked(_checked_rows(rows, policy), policy)


def _direct_checked(checked, policy):
    means, counts, variances = _per_action_stats(checked)
    value = 0.0
    variance = 0.0
    se_available = True
    for action, pi in policy.items():
        if pi == 0.0:
            continue
        if action not in means:
            raise ValueError(
                f"target action {action!r} has no logged rows: "
                f"the direct method cannot price it and will not "
                f"call it zero")
        value += pi * means[action]
        if variances[action] is None:
            se_available = False
        else:
            variance += (pi * pi * variances[action]
                         / counts[action])
    se = math.sqrt(variance) if se_available else None
    result = _summarize(value, se, None, 0, len(checked))
    result["action_counts"] = {a: counts.get(a, 0) for a in policy}
    # The per-action mean E[reward | action] equals the action's
    # mean over the context distribution only when the logging
    # propensity does not depend on context. When the propensity
    # varies within an action, contexts that were served that
    # action more often dominate its observed mean, and this
    # number estimates a target-weighted average of observed
    # action means, not the policy value. IPS and doubly robust
    # stay identified in that case; the direct method does not,
    # so the estimand is labeled instead of letting the number
    # pass as a policy value.
    propensity_range = {}
    for action, mu, _pi, _reward, _att in checked:
        low, high = propensity_range.get(action, (mu, mu))
        propensity_range[action] = (min(low, mu), max(high, mu))
    max_range = max((high - low for low, high
                     in propensity_range.values()), default=0.0)
    result["max_within_action_propensity_range"] = max_range
    result["estimand"] = (
        "policy_value"
        if max_range <= od.RECORDED_PROPENSITY_TOLERANCE
        else "target_weighted_observed_action_means")
    return result


def _fold_assignment(checked, folds):
    """Deterministic fold per row, stable under row reordering.

    Folds come from a SHA-256 hash of the attempt id, so the same
    log always splits the same way with no RNG state and row order
    cannot move a row between folds. Every row must carry an
    attempt id (enforced by the caller); folding by row position
    would make the estimate depend on the order rows happen to be
    listed in. If hashing leaves a fold empty on a tiny input,
    rows are dealt round-robin by hash rank instead, which is
    still a function of the attempt ids alone, and the method
    used is reported either way.
    """
    digests = []
    for _a, _mu, _pi, _r, attempt_id in checked:
        digest = hashlib.sha256(
            str(attempt_id).encode("utf-8")).digest()
        digests.append(int.from_bytes(digest[:8], "big"))
    assignment = [digest % folds for digest in digests]
    if len(set(assignment)) < folds:
        ranked = sorted(range(len(checked)),
                        key=lambda i: digests[i])
        assignment = [0] * len(checked)
        for rank, index in enumerate(ranked):
            assignment[index] = rank % folds
        return assignment, "attempt_id_hash_rank"
    return assignment, "attempt_id_hash"


def doubly_robust(rows, target_probabilities,
                  propensity_clip=DEFAULT_PROPENSITY_CLIP,
                  folds=DEFAULT_FOLDS):
    """Cross-fitted doubly robust estimate, SE, and 95 percent CI.

    The per-action mean-reward model is fitted out of fold and
    each row is scored by the pseudo-outcome
    sum_a pi(a) q(a) + (pi/mu) (reward - q(action)) with q
    fitted without that row's fold, so the estimator does not
    collapse to the in-sample direct method and its standard
    error is the pseudo-outcomes' own standard error. A target
    action unseen in a training fold falls back to the training
    folds' overall mean reward; fallbacks are counted in the
    result. When propensity clipping binds, the clipped rows are
    counted and the estimate carries the clipping bias openly.
    """
    clip = _validate_clip(propensity_clip)
    if (not isinstance(folds, int) or isinstance(folds, bool)
            or folds < 2):
        raise ValueError(
            f"folds must be an integer of at least 2, got {folds!r}")
    policy = od.validate_target_probabilities(target_probabilities)
    return _doubly_robust_checked(
        _checked_rows(rows, policy, require_attempt_id=True),
        policy, clip, folds)


def _doubly_robust_checked(checked, policy, clip, folds):
    n = len(checked)
    observed = {action for action, _mu, _pi, _r, _att in checked}
    unseen = sorted((a for a, pi in policy.items()
                     if pi > 0.0 and a not in observed), key=str)
    if unseen:
        raise ValueError(
            f"target actions {unseen} have no logged rows: "
            f"positivity fails in the sample and no correction "
            f"term can price them")
    if folds > n:
        raise ValueError(
            f"folds={folds} exceeds the {n} logged rows")
    weights, clipped = _weights(checked, clip)
    assignment, fold_method = _fold_assignment(checked, folds)

    totals = {}
    counts = {}
    fold_totals = [dict() for _ in range(folds)]
    fold_counts = [dict() for _ in range(folds)]
    grand_total = 0.0
    fold_grand = [0.0] * folds
    fold_sizes = [0] * folds
    for (action, _mu, _pi, reward, _att), fold in zip(
            checked, assignment):
        totals[action] = totals.get(action, 0.0) + reward
        counts[action] = counts.get(action, 0) + 1
        fold_totals[fold][action] = (
            fold_totals[fold].get(action, 0.0) + reward)
        fold_counts[fold][action] = (
            fold_counts[fold].get(action, 0) + 1)
        grand_total += reward
        fold_grand[fold] += reward
        fold_sizes[fold] += 1

    # Out-of-fold model value per fold, plus the direct component
    # sum_a pi(a) q_fold(a) for every fold.
    fold_model = []
    fold_direct = []
    fallbacks = 0
    for fold in range(folds):
        train_n = n - fold_sizes[fold]
        train_mean = (grand_total - fold_grand[fold]) / train_n
        model = {}
        for action in set(totals) | set(policy):
            train_count = (counts.get(action, 0)
                           - fold_counts[fold].get(action, 0))
            if train_count > 0:
                train_total = (totals.get(action, 0.0)
                               - fold_totals[fold].get(action, 0.0))
                model[action] = train_total / train_count
            else:
                model[action] = train_mean
                if policy.get(action, 0.0) > 0.0:
                    fallbacks += 1
        fold_model.append(model)
        fold_direct.append(sum(pi * model[action]
                               for action, pi in policy.items()))

    pseudo = []
    direct_terms = []
    correction_terms = []
    for (action, _mu, _pi, reward, _att), fold, weight in zip(
            checked, assignment, weights):
        direct = fold_direct[fold]
        correction = weight * (reward - fold_model[fold][action])
        direct_terms.append(direct)
        correction_terms.append(correction)
        pseudo.append(direct + correction)
    value, se = _mean_and_se(pseudo)
    result = _summarize(value, se, clip, clipped, n)
    result["direct_model_value"] = sum(direct_terms) / n
    result["correction_value"] = sum(correction_terms) / n
    result["folds"] = folds
    result["fold_assignment"] = fold_method
    result["direct_model_fallbacks"] = fallbacks
    return result


def _trimmed_ips_checked(checked, propensity_clip, base_value):
    """IPS with weights trimmed at the 95th percentile, and the shift.

    The cap is read off the same weights it trims, so the
    interval is a descriptive sensitivity spread, not an
    inferential interval for a prespecified estimator.
    """
    weights, clipped = _weights(checked, propensity_clip)
    cap = _percentile(sorted(weights), TRIM_PERCENTILE)
    trimmed = [min(w, cap) * reward
               for w, (_a, _mu, _pi, reward, _att)
               in zip(weights, checked)]
    value, se = _mean_and_se(trimmed)
    base = base_value
    result = _summarize(value, se, propensity_clip, clipped,
                        len(checked))
    result["trim_cap"] = cap
    result["shift_from_untrimmed"] = value - base
    return result


def estimate(rows, target_probabilities, target_actions=None,
             recommendations=None,
             propensity_clip=DEFAULT_PROPENSITY_CLIP,
             folds=DEFAULT_FOLDS):
    """Gated policy-value estimate.

    Runs the diagnostics first. When they fail, returns
    ``estimable: False`` with the reasons and no numeric value for
    any estimator. When they pass, returns IPS, SNIPS, direct
    method, and cross-fitted doubly robust values, each with a
    standard error, a 95 percent confidence interval, and the
    prespecified Monte Carlo bound, plus a weight-trimming
    sensitivity check. The declared propensity floor is reported
    at the top level and inside every weighted estimate. A
    malformed target policy, clipping floor, or fold count is a
    caller error and raises ``ValueError``; defects in the log
    itself are gate refusals.
    """
    policy = od.validate_target_probabilities(target_probabilities)
    clip = _validate_clip(propensity_clip)
    if (not isinstance(folds, int) or isinstance(folds, bool)
            or folds < 2):
        raise ValueError(
            f"folds must be an integer of at least 2, got {folds!r}")
    rows = list(rows)
    if target_actions is None:
        target_actions = {a for a, p in policy.items() if p > 0.0}
    diagnostics = od.diagnose(rows, target_actions,
                              recommendations=recommendations,
                              target_probabilities=policy)
    if not diagnostics["estimable"]:
        return {"estimable": False,
                "reasons": diagnostics["reasons"],
                "diagnostics": diagnostics,
                "propensity_clip": clip,
                "ips": None, "snips": None, "direct_method": None,
                "doubly_robust": None, "sensitivity": None}
    checked = _checked_rows(rows, policy)
    ips_result = _ips_checked(checked, clip)
    return {"estimable": True,
            "reasons": [],
            "diagnostics": diagnostics,
            "propensity_clip": clip,
            "ips": ips_result,
            "snips": _snips_checked(checked, clip),
            "direct_method": _direct_checked(checked, policy),
            "doubly_robust": _doubly_robust_checked(
                checked, policy, clip, folds),
            "sensitivity": _trimmed_ips_checked(
                checked, clip, ips_result["value"])}
