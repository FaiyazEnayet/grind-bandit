"""Diagnostics-first off-policy evaluation feasibility gate (GB19).

Logged estimated propensities alone do not validate inverse
propensity scoring. Before any policy value is estimated, this
module checks whether the log can support the target policy at all:

- strict row validation: rewards and timestamps must be finite
  numbers (booleans and numeric strings are rejected, never
  coerced), logging propensities must lie in (0, 1], target
  probabilities in [0, 1], and, when the target policy is supplied,
  each row's target probability must equal the policy's probability
  for the logged action, so the rows and the policy cannot silently
  describe different policies;
- exact exposure linkage: every row must name the recommendation
  that served it, that recommendation must exist, the logged action
  must be the one the recommendation selected, attempt and
  recommendation ids must be unique (a duplicated row would
  otherwise inflate the sample and shrink every standard error),
  and the recommendation record must carry its candidate selection
  probabilities with the logged propensity matching the record's
  probability for the selected action. A record stripped of its
  candidates cannot certify any propensity, so it fails closed
  instead of linking on the selected action alone;
- positivity/support: every action the target policy can take must
  have been served with a positive logging probability, and no taken
  action may carry a zero logging probability;
- propensity Monte Carlo error: the logged propensity is a Monte
  Carlo estimate (GB12). Its standard error is either recorded on
  the row or bounded from the recorded sample count by the worst
  case sqrt(p (1 - p) / samples) <= 0.5 / sqrt(samples). A recorded
  error must be a finite number in [0, 0.5] and a recorded sample
  count a positive integer. When both are recorded they must agree:
  a recorded error far below the binomial plug-in
  sqrt(p (1 - p) / samples) contradicts its own sample count (a
  zero error on a propensity of 0.5 from 10 samples is not a
  measurement, it is a claim the gate would otherwise take on
  faith), with a factor-of-two allowance for add-one smoothing
  shrinkage and no check when the raw frequency is pinned at 0 or
  1, where the plug-in error legitimately vanishes. A row whose
  relative Monte Carlo error is too large fails, and a row with
  neither a recorded error nor a sample count cannot be checked
  and fails closed;
- importance weights: percentiles of pi/mu, the fraction above the
  reporting cap, and a refusal when any weight exceeds the hard cap;
- effective sample size: (sum w)^2 / sum w^2 as a fraction of n;
- time leakage: no outcome may be timestamped before its exposure,
  no outcome may lack a timestamp, and no observed outcome may lack
  an exposure timestamp;
- unique assessment coverage: every target action must have at
  least one observed outcome, and no row may carry a missing reward.

``diagnose`` never raises on malformed log rows and never coerces
them: every defect becomes a named reason. It returns every
diagnostic plus an ``estimable`` flag and a list of ``reasons``.
When any reason is present the log does not identify the target
policy value and no estimator may run: the estimators module
refuses and returns no numeric value.

Thresholds are predeclared below, set before any data is looked at.
They are gates on identifiability, not tuning knobs: a log that
fails them yields "not estimable", never a fabricated score.

Scope limit, stated plainly: the target policy here is a single
context-free distribution over actions. A contextual target policy
pi(action | context) cannot be represented by one probability per
action, and this gate does not pretend otherwise.
"""

from __future__ import annotations

import math

# Minimum rows for any estimate to be attempted. Below this the
# sample is too thin for even a diagnostic verdict to be stable.
MIN_ROWS = 30

# A logging propensity whose Monte Carlo standard error exceeds
# this fraction of the propensity itself is not known accurately
# enough to trust its weight.
MAX_MC_REL_ERROR = 0.10

# Importance weights above the reporting cap are counted; a weight
# above the hard cap refuses estimation outright.
WEIGHT_CAP = 20.0
MAX_WEIGHT = 50.0

# The effective sample size must be at least this fraction of n:
# below it a handful of rows dominate the estimate.
MIN_ESS_FRACTION = 0.10

# Percentiles reported for the importance-weight distribution.
WEIGHT_PERCENTILES = (50, 90, 95, 99)

# Tolerance for probability identities: the target policy must sum
# to 1 and each row's target probability must match the policy, up
# to floating point representation error only.
PROBABILITY_TOLERANCE = 1e-9

# Tolerance for matching a row's logged propensity against the
# candidate probability stored on its recommendation record. The
# record round-trips through JSON, so anything beyond this is a
# different number, not representation error.
RECORDED_PROPENSITY_TOLERANCE = 1e-6


def is_finite_number(value):
    """True only for a real int/float: no booleans, no strings."""
    return type(value) in (int, float) and math.isfinite(value)


def _is_valid_action(action):
    if action is None or isinstance(action, bool):
        return False
    try:
        hash(action)
    except TypeError:
        return False
    return True


def validate_target_probabilities(target_probabilities):
    """Validate a context-free target policy, or raise ValueError.

    The policy must be a non-empty dict mapping actions to finite
    probabilities in [0, 1] that sum to 1 within
    ``PROBABILITY_TOLERANCE``, with at least one action above zero.
    Returns a plain dict of floats. A malformed policy is a caller
    error, not a property of the log, so it raises instead of
    becoming a gate reason.
    """
    if not isinstance(target_probabilities, dict):
        raise ValueError(
            "target_probabilities must be a dict mapping action to "
            "probability")
    if not target_probabilities:
        raise ValueError("target_probabilities must not be empty")
    policy = {}
    for action, probability in target_probabilities.items():
        if not _is_valid_action(action):
            raise ValueError(f"invalid target action: {action!r}")
        if not is_finite_number(probability):
            raise ValueError(
                f"target probability for {action!r} must be a "
                f"finite number, got {probability!r}")
        if probability < 0.0 or probability > 1.0:
            raise ValueError(
                f"target probability for {action!r} must lie in "
                f"[0, 1], got {probability!r}")
        policy[action] = float(probability)
    total = sum(policy.values())
    if abs(total - 1.0) > PROBABILITY_TOLERANCE:
        raise ValueError(
            f"target probabilities must sum to 1, got {total!r}")
    if not any(p > 0.0 for p in policy.values()):
        raise ValueError(
            "target policy puts zero probability on every action")
    return policy


def _percentile(sorted_values, pct):
    """Linear-interpolation percentile of an already sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return float(sorted_values[low])
    frac = rank - low
    return float(sorted_values[low] * (1.0 - frac)
                 + sorted_values[high] * frac)


def _mc_standard_error(row):
    """Monte Carlo standard error of a row's logged propensity.

    Uses the recorded per-row error when present and valid;
    otherwise the worst-case binomial bound from the recorded
    sample count. Returns None when neither is recorded validly,
    which is uncheckable.
    """
    se = row.get("logging_probability_se")
    if se is not None:
        if is_finite_number(se) and 0.0 <= se <= 0.5:
            return float(se)
        return None
    samples = row.get("logging_probability_samples")
    if (isinstance(samples, int)
            and not isinstance(samples, bool) and samples > 0):
        return 0.5 / math.sqrt(samples)
    return None


def _row_defects(rows, target_probabilities):
    """Count strict-validation defects by category.

    Returns a dict of category to row count. Nothing is coerced:
    a boolean reward, a numeric string, a NaN, a propensity above
    1, or a row target probability that disagrees with the policy
    is a defect, not a number waiting to be repaired.
    """
    defects = {}

    def flag(category):
        defects[category] = defects.get(category, 0) + 1

    attempt_ids = set()
    recommendation_ids = set()
    for row in rows:
        if not isinstance(row, dict):
            flag("row is not a dict")
            continue
        action = row.get("action")
        if not _is_valid_action(action):
            flag("missing or invalid action")
            action = None
        attempt_id = row.get("attempt_id")
        if attempt_id is None or isinstance(attempt_id, bool):
            flag("missing attempt_id")
        else:
            try:
                duplicate = attempt_id in attempt_ids
            except TypeError:
                flag("unhashable attempt_id")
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
        reward = row.get("reward")
        if reward is not None and not is_finite_number(reward):
            flag("reward is not a finite number")
        mu = row.get("logging_probability")
        if (not is_finite_number(mu)
                or mu <= 0.0 or mu > 1.0):
            flag("logging propensity outside (0, 1]")
        pi = row.get("target_probability")
        if (not is_finite_number(pi)
                or pi < 0.0 or pi > 1.0):
            flag("target probability outside [0, 1]")
        elif target_probabilities is not None and action is not None:
            policy_pi = target_probabilities.get(action, 0.0)
            if abs(pi - policy_pi) > PROBABILITY_TOLERANCE:
                flag("row target probability disagrees with the "
                     "target policy")
        se = row.get("logging_probability_se")
        if se is not None and (not is_finite_number(se)
                               or se < 0.0 or se > 0.5):
            flag("logging propensity standard error outside "
                 "[0, 0.5]")
        samples = row.get("logging_probability_samples")
        if samples is not None and not (
                isinstance(samples, int)
                and not isinstance(samples, bool) and samples > 0):
            flag("logging propensity sample count is not a "
                 "positive integer")
        if (is_finite_number(se) and 0.0 <= se <= 0.5
                and isinstance(samples, int)
                and not isinstance(samples, bool) and samples > 0
                and is_finite_number(mu) and 0.0 < mu <= 1.0):
            # The recorded error and the recorded sample count
            # describe the same Monte Carlo estimate, so they must
            # be consistent. The plug-in binomial error is
            # sqrt(p (1 - p) / samples); add-one smoothing shrinks
            # the smoothed estimator's error by samples /
            # (samples + candidates), allowed for here by a factor
            # of two. Near p = 0 or p = 1 the raw win frequency can
            # be pinned at exactly 0 or 1, where a zero plug-in
            # error is the honest report, so no check applies
            # inside the smoothing floor.
            floor = 2.0 / (samples + 2.0)
            if floor < mu < 1.0 - floor:
                plug_in = math.sqrt(mu * (1.0 - mu) / samples)
                if se < 0.5 * plug_in:
                    flag("logging propensity standard error "
                         "inconsistent with its sample count")
        for field in ("exposure_ts", "outcome_ts"):
            stamp = row.get(field)
            if stamp is not None and not is_finite_number(stamp):
                flag(f"{field} is not a finite number")
    return defects


def diagnose(rows, target_actions, recommendations=None,
             target_probabilities=None):
    """Run every feasibility diagnostic on logged rows.

    ``rows`` is a list of dicts with keys: ``attempt_id``,
    ``recommendation_id``, ``action``, ``logging_probability``,
    ``target_probability``, ``reward`` (None when missing),
    ``exposure_ts``, ``outcome_ts``, and optionally
    ``logging_probability_se`` or ``logging_probability_samples``.
    ``target_actions`` is the set of actions the target policy can
    take (target probability above zero). ``recommendations`` maps
    recommendation id to the logged recommendation record; without
    it exact exposure linkage cannot be verified and the gate fails
    closed. ``target_probabilities``, when supplied, is validated
    strictly (raising ValueError on a malformed policy) and every
    row's target probability must match it.
    """
    rows = list(rows)
    if target_probabilities is not None:
        target_probabilities = validate_target_probabilities(
            target_probabilities)
    reasons = []
    n = len(rows)

    # --- strict row validation ---------------------------------------
    defects = _row_defects(rows, target_probabilities)
    for category in sorted(defects):
        reasons.append(
            f"invalid rows: {defects[category]} rows carry a "
            f"defect ({category}); nothing is coerced or repaired")
    dict_rows = [row for row in rows if isinstance(row, dict)]

    # --- target action set -------------------------------------------
    try:
        target_actions = set(target_actions)
    except TypeError:
        target_actions = set()
        reasons.append("target_actions is not an iterable of actions")
    invalid_target_actions = [a for a in target_actions
                              if not _is_valid_action(a)]
    if invalid_target_actions:
        reasons.append(
            f"target_actions carries {len(invalid_target_actions)} "
            f"invalid actions")
    target_actions = {a for a in target_actions
                      if _is_valid_action(a)}
    if not target_actions:
        reasons.append("target policy has no action above zero "
                       "probability")
    if target_probabilities is not None:
        policy_actions = {a for a, p in target_probabilities.items()
                          if p > 0.0}
        if target_actions and target_actions != policy_actions:
            reasons.append(
                "target_actions disagrees with target_probabilities: "
                f"gate would check {sorted(target_actions, key=str)} "
                f"but the policy takes "
                f"{sorted(policy_actions, key=str)}")

    # --- exact exposure linkage -------------------------------------
    linked = 0
    linkage_mismatches = 0
    propensity_mismatches = 0
    malformed_records = 0
    if recommendations is None:
        reasons.append(
            "exact exposure linkage cannot be verified: no "
            "recommendation records supplied")
        linkage = {"checked": False, "linked": 0, "total": n,
                   "fraction": 0.0, "mismatches": 0,
                   "propensity_mismatches": 0,
                   "malformed_records": 0}
    elif not isinstance(recommendations, dict):
        reasons.append(
            "exact exposure linkage cannot be verified: "
            "recommendation records are not a dict")
        linkage = {"checked": False, "linked": 0, "total": n,
                   "fraction": 0.0, "mismatches": 0,
                   "propensity_mismatches": 0,
                   "malformed_records": 0}
    else:
        for row in dict_rows:
            rec_id = row.get("recommendation_id")
            try:
                rec = (recommendations.get(rec_id)
                       if rec_id is not None else None)
            except TypeError:
                rec = None
            if rec is None:
                continue
            if not isinstance(rec, dict):
                malformed_records += 1
                continue
            if rec.get("selected_problem_id") != row.get("action"):
                linkage_mismatches += 1
                continue
            candidates = rec.get("candidates")
            if candidates is None:
                # Without the candidate probabilities the record
                # cannot certify the logged propensity. Linking on
                # the selected action alone would let a stripped
                # record bypass the propensity check entirely.
                malformed_records += 1
                continue
            recorded = _recorded_propensity(
                candidates, row.get("action"))
            mu = row.get("logging_probability")
            if recorded is None:
                malformed_records += 1
                continue
            if (is_finite_number(mu)
                    and abs(mu - recorded)
                    > RECORDED_PROPENSITY_TOLERANCE):
                propensity_mismatches += 1
                continue
            linked += 1
        if linked < n:
            reasons.append(
                f"exposure linkage incomplete: {linked} of {n} rows "
                f"link to the recommendation that served them")
        if linkage_mismatches:
            reasons.append(
                f"exposure linkage mismatch: {linkage_mismatches} rows "
                f"log an action different from the one their "
                f"recommendation selected")
        if propensity_mismatches:
            reasons.append(
                f"exposure linkage propensity mismatch: "
                f"{propensity_mismatches} rows log a propensity "
                f"different from the one their recommendation "
                f"record stored for the selected action")
        if malformed_records:
            reasons.append(
                f"malformed recommendation records: "
                f"{malformed_records} records are not dicts or "
                f"carry no usable candidate probability for the "
                f"selected action")
        linkage = {"checked": True, "linked": linked, "total": n,
                   "fraction": linked / n if n else 0.0,
                   "mismatches": linkage_mismatches,
                   "propensity_mismatches": propensity_mismatches,
                   "malformed_records": malformed_records}

    # --- missing outcomes -------------------------------------------
    missing_outcomes = sum(1 for row in dict_rows
                           if row.get("reward") is None)
    if missing_outcomes:
        reasons.append(
            f"missing outcomes: {missing_outcomes} rows carry no "
            f"observed reward, so their contribution cannot be "
            f"weighted without inventing it")

    # --- positivity / support ---------------------------------------
    served_actions = {
        row.get("action") for row in dict_rows
        if is_finite_number(row.get("logging_probability"))
        and row.get("logging_probability") > 0.0}
    zero_support = [action
                    for action in sorted(target_actions, key=str)
                    if action not in served_actions]
    support_fraction = (
        (len(target_actions) - len(zero_support)) / len(target_actions)
        if target_actions else 0.0)
    if zero_support:
        reasons.append(
            "zero support: target actions never served with positive "
            f"logging probability: {zero_support}")
    zero_propensity_rows = sum(
        1 for row in dict_rows
        if is_finite_number(row.get("target_probability"))
        and row.get("target_probability") > 0.0
        and not (is_finite_number(row.get("logging_probability"))
                 and row.get("logging_probability") > 0.0))
    support = {"fraction": support_fraction,
               "zero_support_actions": zero_support,
               "zero_propensity_rows": zero_propensity_rows}

    # --- propensity Monte Carlo error --------------------------------
    uncheckable = 0
    max_rel_error = 0.0
    mc_failures = 0
    for row in dict_rows:
        mu = row.get("logging_probability")
        if not is_finite_number(mu) or mu <= 0.0:
            continue
        se = _mc_standard_error(row)
        if se is None:
            uncheckable += 1
            continue
        rel = se / mu
        max_rel_error = max(max_rel_error, rel)
        if rel > MAX_MC_REL_ERROR:
            mc_failures += 1
    if uncheckable:
        reasons.append(
            f"propensity Monte Carlo error uncheckable on "
            f"{uncheckable} rows: neither a recorded standard error "
            f"nor a sample count is present")
    if mc_failures:
        reasons.append(
            f"propensity Monte Carlo error too large on {mc_failures} "
            f"rows: worst relative error {max_rel_error:.3f} exceeds "
            f"{MAX_MC_REL_ERROR}")
    mc_error = {"max_relative_error": max_rel_error,
                "rows_above_limit": mc_failures,
                "uncheckable_rows": uncheckable}

    # --- importance weights and effective sample size ----------------
    weights = []
    for row in dict_rows:
        mu = row.get("logging_probability")
        pi = row.get("target_probability")
        if (is_finite_number(mu) and mu > 0.0
                and is_finite_number(pi) and pi >= 0.0):
            weights.append(pi / mu)
    weights_sorted = sorted(weights)
    weight_report = {
        f"p{p}": _percentile(weights_sorted, p)
        for p in WEIGHT_PERCENTILES
    }
    weight_report["max"] = max(weights) if weights else 0.0
    weight_report["fraction_above_cap"] = (
        sum(1 for w in weights if w > WEIGHT_CAP) / len(weights)
        if weights else 0.0)
    if weight_report["max"] > MAX_WEIGHT:
        reasons.append(
            f"importance weight {weight_report['max']:.1f} exceeds "
            f"the hard cap {MAX_WEIGHT}")
    sum_w = sum(weights)
    sum_w2 = sum(w * w for w in weights)
    ess = (sum_w * sum_w / sum_w2) if sum_w2 > 0.0 else 0.0
    ess_fraction = ess / n if n else 0.0
    if ess_fraction < MIN_ESS_FRACTION:
        reasons.append(
            f"effective sample size collapsed: ESS {ess:.1f} is "
            f"{ess_fraction:.3f} of n={n}, below the "
            f"{MIN_ESS_FRACTION} minimum")

    # --- time leakage -------------------------------------------------
    leakage = 0
    missing_outcome_ts = 0
    missing_exposure_ts = 0
    for row in dict_rows:
        if row.get("reward") is None:
            continue
        exposure = row.get("exposure_ts")
        outcome = row.get("outcome_ts")
        if outcome is None:
            missing_outcome_ts += 1
        if exposure is None:
            missing_exposure_ts += 1
        elif (is_finite_number(exposure)
              and is_finite_number(outcome)
              and outcome < exposure):
            leakage += 1
    if leakage:
        reasons.append(
            f"time leakage: {leakage} outcomes are timestamped "
            f"before their exposure")
    if missing_outcome_ts:
        reasons.append(
            f"time leakage: {missing_outcome_ts} observed outcomes "
            f"carry no outcome timestamp")
    if missing_exposure_ts:
        reasons.append(
            f"time leakage: {missing_exposure_ts} observed outcomes "
            f"carry no exposure timestamp, so their ordering cannot "
            f"be checked")
    time_leakage = {"count": leakage,
                    "missing_outcome_timestamps": missing_outcome_ts,
                    "missing_exposure_timestamps": missing_exposure_ts}

    # --- unique assessment coverage -----------------------------------
    observed_actions = {row.get("action") for row in dict_rows
                        if row.get("reward") is not None
                        and _is_valid_action(row.get("action"))}
    covered = observed_actions & target_actions
    coverage_fraction = (len(covered) / len(target_actions)
                         if target_actions else 0.0)
    if coverage_fraction < 1.0:
        reasons.append(
            "unique assessment coverage incomplete: only "
            f"{len(covered)} of {len(target_actions)} target actions "
            f"have an observed outcome")
    coverage = {"fraction": coverage_fraction,
                "observed_actions": sorted(observed_actions, key=str),
                "target_actions": sorted(target_actions, key=str)}

    if n < MIN_ROWS:
        reasons.append(
            f"too few rows: n={n} is below the {MIN_ROWS} minimum")

    # --- contextual logging -------------------------------------------
    # A logging propensity that varies within an action means the
    # logging policy depended on context. IPS and doubly robust
    # remain identified for a context-free target in that case,
    # but the per-action observed mean no longer equals the
    # action's mean over the context distribution, so the direct
    # method stops estimating the policy value. This is reported,
    # not refused, and the estimators label the direct method's
    # estimand accordingly.
    propensity_range = {}
    for row in dict_rows:
        action = row.get("action")
        mu = row.get("logging_probability")
        if _is_valid_action(action) and is_finite_number(mu):
            low, high = propensity_range.get(action, (mu, mu))
            propensity_range[action] = (min(low, mu), max(high, mu))
    max_propensity_range = max(
        (high - low for low, high in propensity_range.values()),
        default=0.0)
    contextual_logging = {
        "propensity_varies_within_action": (
            max_propensity_range > RECORDED_PROPENSITY_TOLERANCE),
        "max_within_action_propensity_range": max_propensity_range,
    }

    return {
        "estimable": not reasons,
        "reasons": reasons,
        "n_rows": n,
        "invalid_rows": defects,
        "linkage": linkage,
        "missing_outcomes": missing_outcomes,
        "support": support,
        "propensity_mc_error": mc_error,
        "importance_weights": weight_report,
        "effective_sample_size": ess,
        "effective_sample_size_fraction": ess_fraction,
        "time_leakage": time_leakage,
        "unique_assessment_coverage": coverage,
        "contextual_logging": contextual_logging,
    }


def _recorded_propensity(candidates, action):
    """Candidate probability a record stored for ``action``.

    Returns None when the candidate list is malformed or carries
    no usable probability for the action. Candidate probabilities
    must each lie in [0, 1] and sum to 1 within
    ``RECORDED_PROPENSITY_TOLERANCE``: a candidate set that does
    not describe a distribution cannot certify a propensity.
    """
    if not isinstance(candidates, list) or not candidates:
        return None
    total = 0.0
    recorded = None
    for candidate in candidates:
        if not isinstance(candidate, dict):
            return None
        probability = candidate.get(
            "estimated_selection_probability")
        if (not is_finite_number(probability)
                or probability < 0.0 or probability > 1.0):
            return None
        total += probability
        if candidate.get("problem_id") == action:
            if recorded is not None:
                return None
            recorded = float(probability)
    if abs(total - 1.0) > RECORDED_PROPENSITY_TOLERANCE:
        return None
    return recorded
