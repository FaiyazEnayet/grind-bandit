package com.grindbandit.research;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;
import com.grindbandit.math.VectorOps;
import java.util.Arrays;

/**
 * Paired statistical policy comparison utilities matching
 * {@code grindbandit.research.policy_comparison}: paired normal intervals,
 * deterministic paired bootstrap confidence intervals, paired sign-flip
 * permutation tests, and Holm-Bonferroni multiple-comparison adjustments.
 */
public final class PolicyComparison {

    public record PairedComparisonResult(
            String challengerName,
            String baselineName,
            int nPairs,
            double meanChallenger,
            double meanBaseline,
            double meanDifference,
            Double standardError,
            Double ci95Low,
            Double ci95High,
            Double bootstrapCiLow,
            Double bootstrapCiHigh,
            double permutationPValue,
            boolean significantPositive) {
    }

    private PolicyComparison() {
    }

    /**
     * Paired comparison between challenger and baseline per-seed (or per-cluster)
     * outcome arrays.
     */
    public static PairedComparisonResult comparePaired(
            String challengerName,
            String baselineName,
            double[] challengerScores,
            double[] baselineScores,
            int bootstrapSamples,
            long seed) {
        MathGuards.requireSameLength(challengerScores, baselineScores, "challengerScores", "baselineScores");
        MathGuards.requireNonEmpty(challengerScores, "challengerScores");
        MathGuards.requirePositiveInt(bootstrapSamples, "bootstrapSamples");

        int n = challengerScores.length;
        double[] diffs = VectorOps.sub(challengerScores, baselineScores);
        DescriptiveStats.MeanAndSe stats = DescriptiveStats.meanAndSe(diffs);
        Double ciLo = null;
        Double ciHi = null;
        if (stats.standardError() != null) {
            double half = SpecialFunctions.CI_95_Z * stats.standardError();
            ciLo = stats.mean() - half;
            ciHi = stats.mean() + half;
        }

        double[] bootCi = pairedBootstrapCi(diffs, bootstrapSamples, 0.95, seed);
        double pVal = pairedSignFlipPValue(diffs, Math.min(bootstrapSamples, 5_000), seed + 991L);
        boolean sigPos = bootCi[0] > 0.0 && pVal < 0.05;

        return new PairedComparisonResult(
                challengerName,
                baselineName,
                n,
                DescriptiveStats.mean(challengerScores),
                DescriptiveStats.mean(baselineScores),
                stats.mean(),
                stats.standardError(),
                ciLo,
                ciHi,
                bootCi[0],
                bootCi[1],
                pVal,
                sigPos);
    }

    public static double[] pairedBootstrapCi(double[] diffs, int resamples, double level, long seed) {
        MathGuards.requireNonEmpty(diffs, "diffs");
        MathGuards.requirePositiveInt(resamples, "resamples");
        MathGuards.requireOpenInterval(level, 0.0, 1.0, "level");
        DeterministicRng rng = new DeterministicRng(seed);
        int n = diffs.length;
        double[] means = new double[resamples];
        for (int b = 0; b < resamples; b++) {
            double sum = 0.0;
            for (int i = 0; i < n; i++) {
                sum += diffs[rng.nextInt(n)];
            }
            means[b] = sum / n;
        }
        Arrays.sort(means);
        double alpha = (1.0 - level) / 2.0;
        return new double[] {
            DescriptiveStats.percentileSorted(means, alpha * 100.0),
            DescriptiveStats.percentileSorted(means, (1.0 - alpha) * 100.0)
        };
    }

    /**
     * Two-sided paired sign-flip randomization p-value.
     */
    public static double pairedSignFlipPValue(double[] diffs, int permutations, long seed) {
        MathGuards.requireNonEmpty(diffs, "diffs");
        MathGuards.requirePositiveInt(permutations, "permutations");
        double observed = Math.abs(DescriptiveStats.mean(diffs));
        DeterministicRng rng = new DeterministicRng(seed);
        int extreme = 0;
        int n = diffs.length;
        for (int p = 0; p < permutations; p++) {
            double sum = 0.0;
            for (int i = 0; i < n; i++) {
                sum += rng.nextBernoulli(0.5) ? diffs[i] : -diffs[i];
            }
            if (Math.abs(sum / n) >= observed - 1e-15) {
                extreme++;
            }
        }
        return (extreme + 1.0) / (permutations + 1.0);
    }

    /**
     * Holm-Bonferroni step-down adjusted p-values controlling family-wise error rate.
     */
    public static double[] holmBonferroni(double[] pValues) {
        MathGuards.requireNonEmpty(pValues, "pValues");
        int m = pValues.length;
        Integer[] order = new Integer[m];
        for (int i = 0; i < m; i++) {
            MathGuards.requireProbability(pValues[i], "pValues[" + i + "]");
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> Double.compare(pValues[a], pValues[b]));
        double[] adjusted = new double[m];
        double runningMax = 0.0;
        for (int rank = 0; rank < m; rank++) {
            int idx = order[rank];
            double scaled = Math.min(1.0, pValues[idx] * (m - rank));
            runningMax = Math.max(runningMax, scaled);
            adjusted[idx] = runningMax;
        }
        return adjusted;
    }
}
