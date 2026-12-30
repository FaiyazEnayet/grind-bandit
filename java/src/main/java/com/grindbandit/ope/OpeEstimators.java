package com.grindbandit.ope;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.StableHash;
import com.grindbandit.model.LoggedRow;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

/**
 * Context-free off-policy evaluation estimators matching
 * {@code grindbandit.research.ope_estimators} within {@code 1e-12}:
 * IPS, clipped IPS, SNIPS (with delta-method SE), direct method (with
 * contextual-logging estimand labeling), cross-fitted doubly robust (with
 * SHA-256 attempt-id fold assignment), and 95th-percentile trimmed IPS
 * sensitivity analysis.
 */
public final class OpeEstimators {

    private record CheckedRow(String action, double mu, double pi, double reward, String attemptId) {
    }

    private record WeightsResult(double[] weights, int clippedRows) {
    }

    private OpeEstimators() {
    }

    public static Double validateClip(Double propensityClip) {
        if (propensityClip == null) {
            return null;
        }
        return MathGuards.requireOpenUnitLeft(propensityClip, "propensityClip");
    }

    private static List<CheckedRow> checkRows(
            List<LoggedRow> rows,
            Map<String, Double> targetPolicy,
            boolean requireAttemptId) {
        MathGuards.requireNonEmpty(rows, "rows");
        List<CheckedRow> out = new ArrayList<>(rows.size());
        Set<String> seenIds = new HashSet<>();
        for (int i = 0; i < rows.size(); i++) {
            LoggedRow row = rows.get(i);
            if (row == null) {
                throw new IllegalArgumentException("row " + i + " is null");
            }
            String action = MathGuards.requireNonBlank(row.action(), "row[" + i + "].action");
            double mu = MathGuards.requireOpenUnitLeft(
                    row.loggingProbability(), "row[" + i + "].loggingProbability");
            double pi = MathGuards.requireProbability(
                    row.targetProbability(), "row[" + i + "].targetProbability");
            if (targetPolicy != null) {
                double policyPi = targetPolicy.getOrDefault(action, 0.0);
                if (Math.abs(pi - policyPi) > OpeConstants.PROBABILITY_TOLERANCE) {
                    throw new IllegalArgumentException(
                            "row " + i + " target probability " + pi
                                    + " disagrees with target policy value " + policyPi
                                    + " for action '" + action + "'");
                }
            }
            if (row.reward() == null) {
                throw new IllegalArgumentException("row " + i + " reward is missing");
            }
            double reward = MathGuards.requireFinite(row.reward(), "row[" + i + "].reward");
            String attemptId = row.attemptId();
            if (attemptId == null || attemptId.isBlank()) {
                if (requireAttemptId) {
                    throw new IllegalArgumentException(
                            "row " + i + " has no attemptId: cross-fitting hashes attemptId");
                }
                attemptId = null;
            } else if (!seenIds.add(attemptId)) {
                throw new IllegalArgumentException("row " + i + " duplicates attemptId '" + attemptId + "'");
            }
            out.add(new CheckedRow(action, mu, pi, reward, attemptId));
        }
        return out;
    }

    private static WeightsResult computeWeights(List<CheckedRow> checked, Double propensityClip) {
        double[] weights = new double[checked.size()];
        int clipped = 0;
        for (int i = 0; i < checked.size(); i++) {
            CheckedRow r = checked.get(i);
            double mu = r.mu();
            if (propensityClip != null && mu < propensityClip) {
                clipped++;
                mu = propensityClip;
            }
            weights[i] = r.pi() / mu;
        }
        return new WeightsResult(weights, clipped);
    }

    private static EstimatorResult summarize(
            double value,
            Double se,
            Double propensityClip,
            int clippedRows,
            int nRows,
            String estimand,
            Map<String, Object> extra) {
        if (!Double.isFinite(value) || (se != null && !Double.isFinite(se))) {
            throw new IllegalArgumentException(
                    "estimate overflowed to a non-finite value in double precision");
        }
        if (se == null) {
            return new EstimatorResult(
                    value, null, null, null, null,
                    OpeConstants.CONFIDENCE_LEVEL, propensityClip, clippedRows, nRows, estimand, extra);
        }
        double half = OpeConstants.CI_Z * se;
        return new EstimatorResult(
                value, se, OpeConstants.Z_BOUND * se,
                value - half, value + half,
                OpeConstants.CONFIDENCE_LEVEL, propensityClip, clippedRows, nRows, estimand, extra);
    }

    public static EstimatorResult ips(
            List<LoggedRow> rows, Map<String, Double> targetProbabilities, Double propensityClip) {
        Double clip = validateClip(propensityClip);
        Map<String, Double> policy = targetProbabilities == null
                ? null
                : OpeDiagnostics.validateTargetProbabilities(targetProbabilities);
        return ipsChecked(checkRows(rows, policy, false), clip);
    }

    public static EstimatorResult ips(List<LoggedRow> rows, Map<String, Double> targetProbabilities) {
        return ips(rows, targetProbabilities, OpeConstants.DEFAULT_PROPENSITY_CLIP);
    }

    static EstimatorResult ipsChecked(List<CheckedRow> checked, Double clip) {
        WeightsResult wr = computeWeights(checked, clip);
        double[] terms = new double[checked.size()];
        for (int i = 0; i < checked.size(); i++) {
            terms[i] = wr.weights()[i] * checked.get(i).reward();
        }
        DescriptiveStats.MeanAndSe stats = DescriptiveStats.meanAndSe(terms);
        return summarize(stats.mean(), stats.standardError(), clip, wr.clippedRows(),
                checked.size(), "policy_value", Map.of());
    }

    public static EstimatorResult snips(
            List<LoggedRow> rows, Map<String, Double> targetProbabilities, Double propensityClip) {
        Double clip = validateClip(propensityClip);
        Map<String, Double> policy = targetProbabilities == null
                ? null
                : OpeDiagnostics.validateTargetProbabilities(targetProbabilities);
        return snipsChecked(checkRows(rows, policy, false), clip);
    }

    public static EstimatorResult snips(List<LoggedRow> rows, Map<String, Double> targetProbabilities) {
        return snips(rows, targetProbabilities, OpeConstants.DEFAULT_PROPENSITY_CLIP);
    }

    static EstimatorResult snipsChecked(List<CheckedRow> checked, Double clip) {
        WeightsResult wr = computeWeights(checked, clip);
        double[] w = wr.weights();
        int n = w.length;
        double sumW = 0.0;
        double sumWR = 0.0;
        for (int i = 0; i < n; i++) {
            sumW += w[i];
            sumWR += w[i] * checked.get(i).reward();
        }
        if (sumW == 0.0) {
            throw new IllegalArgumentException(
                    "target policy puts zero probability on every logged action: SNIPS is undefined");
        }
        double value = sumWR / sumW;
        double meanW = sumW / n;
        double[] residuals = new double[n];
        for (int i = 0; i < n; i++) {
            residuals[i] = w[i] * checked.get(i).reward() - value * w[i];
        }
        DescriptiveStats.MeanAndSe residStats = DescriptiveStats.meanAndSe(residuals);
        Double se = residStats.standardError() == null ? null : residStats.standardError() / meanW;
        return summarize(value, se, clip, wr.clippedRows(), n, "policy_value", Map.of());
    }

    public static EstimatorResult directMethod(
            List<LoggedRow> rows, Map<String, Double> targetProbabilities) {
        Map<String, Double> policy = OpeDiagnostics.validateTargetProbabilities(targetProbabilities);
        return directChecked(checkRows(rows, policy, false), policy);
    }

    static EstimatorResult directChecked(List<CheckedRow> checked, Map<String, Double> policy) {
        Map<String, Double> totals = new HashMap<>();
        Map<String, Integer> counts = new HashMap<>();
        for (CheckedRow r : checked) {
            totals.merge(r.action(), r.reward(), Double::sum);
            counts.merge(r.action(), 1, Integer::sum);
        }
        Map<String, Double> means = new HashMap<>();
        for (Map.Entry<String, Double> e : totals.entrySet()) {
            means.put(e.getKey(), e.getValue() / counts.get(e.getKey()));
        }
        Map<String, Double> ss = new HashMap<>();
        for (CheckedRow r : checked) {
            double d = r.reward() - means.get(r.action());
            ss.merge(r.action(), d * d, Double::sum);
        }

        double value = 0.0;
        double variance = 0.0;
        boolean seAvailable = true;
        for (Map.Entry<String, Double> e : policy.entrySet()) {
            String action = e.getKey();
            double pi = e.getValue();
            if (pi == 0.0) {
                continue;
            }
            if (!means.containsKey(action)) {
                throw new IllegalArgumentException(
                        "target action '" + action + "' has no logged rows for direct method");
            }
            value += pi * means.get(action);
            int c = counts.get(action);
            if (c <= 1) {
                seAvailable = false;
            } else {
                double s2 = ss.getOrDefault(action, 0.0) / (c - 1);
                variance += (pi * pi * s2) / c;
            }
        }
        Double se = seAvailable ? Math.sqrt(variance) : null;

        Map<String, double[]> propRange = new HashMap<>();
        for (CheckedRow r : checked) {
            double[] range = propRange.get(r.action());
            if (range == null) {
                propRange.put(r.action(), new double[] {r.mu(), r.mu()});
            } else {
                range[0] = Math.min(range[0], r.mu());
                range[1] = Math.max(range[1], r.mu());
            }
        }
        double maxRange = 0.0;
        for (double[] range : propRange.values()) {
            maxRange = Math.max(maxRange, range[1] - range[0]);
        }
        String estimand = maxRange <= OpeConstants.RECORDED_PROPENSITY_TOLERANCE
                ? "policy_value"
                : "target_weighted_observed_action_means";

        Map<String, Integer> actionCounts = new LinkedHashMap<>();
        for (String a : policy.keySet()) {
            actionCounts.put(a, counts.getOrDefault(a, 0));
        }
        Map<String, Object> extra = new LinkedHashMap<>();
        extra.put("action_counts", Collections.unmodifiableMap(actionCounts));
        extra.put("max_within_action_propensity_range", maxRange);
        return summarize(value, se, null, 0, checked.size(), estimand, extra);
    }

    public static EstimatorResult doublyRobust(
            List<LoggedRow> rows,
            Map<String, Double> targetProbabilities,
            Double propensityClip,
            int folds) {
        Double clip = validateClip(propensityClip);
        MathGuards.requireAtLeast(folds, 2, "folds");
        Map<String, Double> policy = OpeDiagnostics.validateTargetProbabilities(targetProbabilities);
        return doublyRobustChecked(checkRows(rows, policy, true), policy, clip, folds);
    }

    public static EstimatorResult doublyRobust(
            List<LoggedRow> rows, Map<String, Double> targetProbabilities) {
        return doublyRobust(rows, targetProbabilities,
                OpeConstants.DEFAULT_PROPENSITY_CLIP, OpeConstants.DEFAULT_FOLDS);
    }

    static EstimatorResult doublyRobustChecked(
            List<CheckedRow> checked, Map<String, Double> policy, Double clip, int folds) {
        int n = checked.size();
        Set<String> observed = new HashSet<>();
        String[] attemptIds = new String[n];
        for (int i = 0; i < n; i++) {
            observed.add(checked.get(i).action());
            attemptIds[i] = checked.get(i).attemptId();
        }
        List<String> unseen = new ArrayList<>();
        for (Map.Entry<String, Double> e : policy.entrySet()) {
            if (e.getValue() > 0.0 && !observed.contains(e.getKey())) {
                unseen.add(e.getKey());
            }
        }
        if (!unseen.isEmpty()) {
            Collections.sort(unseen);
            throw new IllegalArgumentException(
                    "target actions " + unseen + " have no logged rows: positivity fails");
        }
        if (folds > n) {
            throw new IllegalArgumentException("folds=" + folds + " exceeds " + n + " logged rows");
        }

        WeightsResult wr = computeWeights(checked, clip);
        StableHash.FoldAssignment fa = StableHash.assignFolds(attemptIds, folds);
        int[] assignment = fa.folds();

        Map<String, Double> totals = new HashMap<>();
        Map<String, Integer> counts = new HashMap<>();
        List<Map<String, Double>> foldTotals = new ArrayList<>(folds);
        List<Map<String, Integer>> foldCounts = new ArrayList<>(folds);
        for (int f = 0; f < folds; f++) {
            foldTotals.add(new HashMap<>());
            foldCounts.add(new HashMap<>());
        }
        double grandTotal = 0.0;
        double[] foldGrand = new double[folds];
        int[] foldSizes = new int[folds];
        for (int i = 0; i < n; i++) {
            CheckedRow r = checked.get(i);
            int f = assignment[i];
            totals.merge(r.action(), r.reward(), Double::sum);
            counts.merge(r.action(), 1, Integer::sum);
            foldTotals.get(f).merge(r.action(), r.reward(), Double::sum);
            foldCounts.get(f).merge(r.action(), 1, Integer::sum);
            grandTotal += r.reward();
            foldGrand[f] += r.reward();
            foldSizes[f]++;
        }

        Set<String> allActions = new TreeSet<>(totals.keySet());
        allActions.addAll(policy.keySet());
        List<Map<String, Double>> foldModels = new ArrayList<>(folds);
        double[] foldDirect = new double[folds];
        int fallbacks = 0;
        for (int f = 0; f < folds; f++) {
            int trainN = n - foldSizes[f];
            double trainMean = (grandTotal - foldGrand[f]) / trainN;
            Map<String, Double> model = new HashMap<>();
            for (String action : allActions) {
                int trainCount = counts.getOrDefault(action, 0)
                        - foldCounts.get(f).getOrDefault(action, 0);
                if (trainCount > 0) {
                    double trainTotal = totals.getOrDefault(action, 0.0)
                            - foldTotals.get(f).getOrDefault(action, 0.0);
                    model.put(action, trainTotal / trainCount);
                } else {
                    model.put(action, trainMean);
                    if (policy.getOrDefault(action, 0.0) > 0.0) {
                        fallbacks++;
                    }
                }
            }
            foldModels.add(model);
            double dir = 0.0;
            for (Map.Entry<String, Double> e : policy.entrySet()) {
                dir += e.getValue() * model.get(e.getKey());
            }
            foldDirect[f] = dir;
        }

        double[] pseudo = new double[n];
        double directSum = 0.0;
        double corrSum = 0.0;
        for (int i = 0; i < n; i++) {
            CheckedRow r = checked.get(i);
            int f = assignment[i];
            double dir = foldDirect[f];
            double corr = wr.weights()[i] * (r.reward() - foldModels.get(f).get(r.action()));
            directSum += dir;
            corrSum += corr;
            pseudo[i] = dir + corr;
        }
        DescriptiveStats.MeanAndSe stats = DescriptiveStats.meanAndSe(pseudo);
        Map<String, Object> extra = new LinkedHashMap<>();
        extra.put("direct_model_value", directSum / n);
        extra.put("correction_value", corrSum / n);
        extra.put("folds", folds);
        extra.put("fold_assignment", fa.method());
        extra.put("direct_model_fallbacks", fallbacks);
        return summarize(stats.mean(), stats.standardError(), clip, wr.clippedRows(),
                n, "policy_value", extra);
    }

    static EstimatorResult trimmedIpsChecked(
            List<CheckedRow> checked, Double clip, double baseValue) {
        WeightsResult wr = computeWeights(checked, clip);
        double[] sorted = Arrays.copyOf(wr.weights(), wr.weights().length);
        Arrays.sort(sorted);
        double cap = DescriptiveStats.percentileSorted(sorted, OpeConstants.TRIM_PERCENTILE);
        double[] trimmed = new double[checked.size()];
        for (int i = 0; i < checked.size(); i++) {
            trimmed[i] = Math.min(wr.weights()[i], cap) * checked.get(i).reward();
        }
        DescriptiveStats.MeanAndSe stats = DescriptiveStats.meanAndSe(trimmed);
        Map<String, Object> extra = new LinkedHashMap<>();
        extra.put("trim_cap", cap);
        extra.put("shift_from_untrimmed", stats.mean() - baseValue);
        return summarize(stats.mean(), stats.standardError(), clip, wr.clippedRows(),
                checked.size(), "trimmed_ips_sensitivity", extra);
    }

    static List<CheckedRow> toChecked(List<LoggedRow> rows, Map<String, Double> policy) {
        return checkRows(rows, policy, false);
    }
}
