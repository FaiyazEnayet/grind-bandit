package com.grindbandit.ope;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import java.util.List;

/**
 * Off-policy evaluation estimators for ranked slates and recommendation lists:
 * Independent IPS (IIPS), Position-Discounted IIPS, and PseudoInverse (PI) estimator.
 */
public final class SlateOpeEstimators {

    public record SlateRow(
            int[] loggedActions,
            int[] targetActions,
            double[] loggedSlotProps,
            double[] targetSlotProps,
            double[] slotRewards,
            double slateReward) {
        public SlateRow {
            MathGuards.requireNonNull(loggedActions, "loggedActions");
            MathGuards.requireNonNull(targetActions, "targetActions");
            MathGuards.requireNonNull(loggedSlotProps, "loggedSlotProps");
            MathGuards.requireNonNull(targetSlotProps, "targetSlotProps");
            MathGuards.requireNonNull(slotRewards, "slotRewards");
            int k = loggedActions.length;
            if (k == 0 || targetActions.length != k || loggedSlotProps.length != k
                    || targetSlotProps.length != k || slotRewards.length != k) {
                throw new IllegalArgumentException("All slate arrays must be non-empty and equal length");
            }
            MathGuards.requireFinite(slateReward, "slateReward");
            for (int i = 0; i < k; i++) {
                MathGuards.requireOpenUnitLeft(loggedSlotProps[i], "loggedSlotProps[" + i + "]");
                MathGuards.requireProbability(targetSlotProps[i], "targetSlotProps[" + i + "]");
                MathGuards.requireFinite(slotRewards[i], "slotRewards[" + i + "]");
            }
        }
    }

    public record SlateEstimate(
            String estimatorName,
            double value,
            double standardError,
            double effectiveSampleSize,
            int slateCount) {
    }

    private SlateOpeEstimators() {
    }

    /**
     * Independent IPS (IIPS) assuming additive slot-level reward decomposition.
     */
    public static SlateEstimate independentIps(List<SlateRow> rows, double weightCap) {
        MathGuards.requireNonEmpty(rows, "rows");
        MathGuards.requirePositive(weightCap, "weightCap");
        int n = rows.size();
        double[] terms = new double[n];
        double[] weights = new double[n];
        for (int i = 0; i < n; i++) {
            SlateRow row = rows.get(i);
            double sum = 0.0;
            double wSum = 0.0;
            for (int k = 0; k < row.loggedActions().length; k++) {
                double w = row.loggedActions()[k] == row.targetActions()[k]
                        ? Math.min(weightCap, row.targetSlotProps()[k] / row.loggedSlotProps()[k])
                        : 0.0;
                sum += w * row.slotRewards()[k];
                wSum += w;
            }
            terms[i] = sum;
            weights[i] = wSum / row.loggedActions().length;
        }
        DescriptiveStats.MeanAndSe stats = DescriptiveStats.meanAndSe(terms);
        double se = stats.standardError() == null ? 0.0 : stats.standardError();
        double ess = DescriptiveStats.kishEss(weights);
        return new SlateEstimate("slate_iips", stats.mean(), se, ess, n);
    }

    /**
     * PseudoInverse (PI) estimator using per-slot marginal importance weights.
     */
    public static SlateEstimate pseudoInverse(List<SlateRow> rows, double weightCap) {
        MathGuards.requireNonEmpty(rows, "rows");
        MathGuards.requirePositive(weightCap, "weightCap");
        int n = rows.size();
        double[] terms = new double[n];
        double[] weights = new double[n];
        for (int i = 0; i < n; i++) {
            SlateRow row = rows.get(i);
            int kLen = row.loggedActions().length;
            double slotWeightSum = 0.0;
            for (int k = 0; k < kLen; k++) {
                double ind = row.loggedActions()[k] == row.targetActions()[k] ? 1.0 : 0.0;
                double w = ind * (row.targetSlotProps()[k] / row.loggedSlotProps()[k]);
                slotWeightSum += Math.min(weightCap, w);
            }
            double piWeight = slotWeightSum - (kLen - 1.0);
            piWeight = MathGuards.clamp(piWeight, -weightCap, weightCap);
            terms[i] = piWeight * row.slateReward();
            weights[i] = Math.abs(piWeight);
        }
        DescriptiveStats.MeanAndSe stats = DescriptiveStats.meanAndSe(terms);
        double se = stats.standardError() == null ? 0.0 : stats.standardError();
        double ess = VectorOps.sum(weights) > 0.0 ? DescriptiveStats.kishEss(weights) : 0.0;
        return new SlateEstimate("slate_pseudoinverse", stats.mean(), se, ess, n);
    }

    /**
     * Exact joint slate IPS (high variance for large slates, unbiased under overlap).
     */
    public static SlateEstimate jointIps(List<SlateRow> rows, double weightCap) {
        MathGuards.requireNonEmpty(rows, "rows");
        MathGuards.requirePositive(weightCap, "weightCap");
        int n = rows.size();
        double[] terms = new double[n];
        double[] weights = new double[n];
        for (int i = 0; i < n; i++) {
            SlateRow row = rows.get(i);
            boolean exactMatch = true;
            double logRatio = 0.0;
            for (int k = 0; k < row.loggedActions().length; k++) {
                if (row.loggedActions()[k] != row.targetActions()[k]) {
                    exactMatch = false;
                    break;
                }
                double tp = row.targetSlotProps()[k];
                if (tp <= 0.0) {
                    exactMatch = false;
                    break;
                }
                logRatio += Math.log(tp) - Math.log(row.loggedSlotProps()[k]);
            }
            double w = exactMatch ? Math.min(weightCap, Math.exp(Math.min(logRatio, 50.0))) : 0.0;
            weights[i] = w;
            terms[i] = w * row.slateReward();
        }
        DescriptiveStats.MeanAndSe stats = DescriptiveStats.meanAndSe(terms);
        double se = stats.standardError() == null ? 0.0 : stats.standardError();
        double ess = VectorOps.sum(weights) > 0.0 ? DescriptiveStats.kishEss(weights) : 0.0;
        return new SlateEstimate("slate_joint_ips", stats.mean(), se, ess, n);
    }
}
