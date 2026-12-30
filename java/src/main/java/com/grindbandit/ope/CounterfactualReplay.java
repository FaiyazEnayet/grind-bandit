package com.grindbandit.ope;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.model.LoggedRow;
import java.util.List;
import java.util.function.Function;

/**
 * Unbiased rejection-sampling counterfactual replay (Li et al. 2011) over
 * logged bandit interactions with optional propensity weighting fallback.
 */
public final class CounterfactualReplay {

    public record ReplayResult(
            int totalLogged,
            int matchedCount,
            double matchRate,
            double estimatedReward,
            double standardError,
            double cumulativeReward) {
    }

    private CounterfactualReplay() {
    }

    public static ReplayResult replay(List<LoggedRow> rows, Function<LoggedRow, String> targetPolicyAction) {
        MathGuards.requireNonEmpty(rows, "rows");
        MathGuards.requireNonNull(targetPolicyAction, "targetPolicyAction");
        double sum = 0.0;
        int matched = 0;
        double[] matchedRewards = new double[rows.size()];
        for (LoggedRow row : rows) {
            if (!row.hasObservedReward()) {
                continue;
            }
            String target = targetPolicyAction.apply(row);
            if (target != null && target.equals(row.action())) {
                matchedRewards[matched++] = row.reward();
                sum += row.reward();
            }
        }
        if (matched == 0) {
            return new ReplayResult(rows.size(), 0, 0.0, Double.NaN, Double.NaN, 0.0);
        }
        double[] trimmed = new double[matched];
        System.arraycopy(matchedRewards, 0, trimmed, 0, matched);
        DescriptiveStats.MeanAndSe stats = DescriptiveStats.meanAndSe(trimmed);
        double se = stats.standardError() == null ? 0.0 : stats.standardError();
        return new ReplayResult(
                rows.size(),
                matched,
                (double) matched / rows.size(),
                stats.mean(),
                se,
                sum);
    }

    /**
     * Propensity-normalized replay accounting for non-uniform logging policies.
     */
    public static ReplayResult inversePropensityReplay(
            List<LoggedRow> rows,
            Function<LoggedRow, String> targetPolicyAction,
            double weightCap) {
        MathGuards.requireNonEmpty(rows, "rows");
        MathGuards.requireNonNull(targetPolicyAction, "targetPolicyAction");
        MathGuards.requirePositive(weightCap, "weightCap");
        int n = rows.size();
        double[] terms = new double[n];
        double wSum = 0.0;
        int matched = 0;
        for (int i = 0; i < n; i++) {
            LoggedRow row = rows.get(i);
            if (!row.hasObservedReward()) {
                continue;
            }
            String target = targetPolicyAction.apply(row);
            if (target != null && target.equals(row.action())) {
                double w = Math.min(weightCap, 1.0 / row.loggingProbability());
                terms[i] = w * row.reward();
                wSum += w;
                matched++;
            }
        }
        if (matched == 0 || wSum <= 0.0) {
            return new ReplayResult(n, 0, 0.0, Double.NaN, Double.NaN, 0.0);
        }
        double est = 0.0;
        for (double t : terms) {
            est += t;
        }
        double snips = est / wSum;
        DescriptiveStats.MeanAndSe stats = DescriptiveStats.meanAndSe(terms);
        double se = stats.standardError() == null ? 0.0 : stats.standardError();
        return new ReplayResult(n, matched, (double) matched / n, snips, se, est);
    }
}
