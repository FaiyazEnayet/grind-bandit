package com.grindbandit.calibration;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;

/**
 * Paired statistical comparison of two probability calibrators or predictors
 * using paired bootstrap intervals for Brier score, log-loss, and ECE deltas.
 */
public final class CalibrationCurveComparator {

    public record MetricDelta(
            String metricName,
            double modelA,
            double modelB,
            double deltaAMinusB,
            double ciLower,
            double ciUpper,
            boolean significant) {
    }

    public record ComparisonReport(
            MetricDelta brier,
            MetricDelta logLoss,
            MetricDelta ece,
            int sampleCount,
            int bootstrapIterations) {
    }

    private CalibrationCurveComparator() {
    }

    public static ComparisonReport compare(
            double[] probsA,
            double[] probsB,
            double[] outcomes,
            int numBins,
            int bootstrapIters,
            double alpha,
            long seed) {
        MathGuards.requireSameLength(probsA, probsB, "probsA", "probsB");
        MathGuards.requireSameLength(probsA, outcomes, "probsA", "outcomes");
        MathGuards.requireAtLeast(numBins, 1, "numBins");
        MathGuards.requireAtLeast(bootstrapIters, 20, "bootstrapIters");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");

        int n = outcomes.length;
        double[] brierA = new double[n];
        double[] brierB = new double[n];
        double[] llA = new double[n];
        double[] llB = new double[n];
        for (int i = 0; i < n; i++) {
            double da = probsA[i] - outcomes[i];
            double db = probsB[i] - outcomes[i];
            brierA[i] = da * da;
            brierB[i] = db * db;
            llA[i] = SpecialFunctions.binaryCrossEntropy(probsA[i], outcomes[i], 1e-12);
            llB[i] = SpecialFunctions.binaryCrossEntropy(probsB[i], outcomes[i], 1e-12);
        }

        double obsBrierA = DescriptiveStats.mean(brierA);
        double obsBrierB = DescriptiveStats.mean(brierB);
        double obsLlA = DescriptiveStats.mean(llA);
        double obsLlB = DescriptiveStats.mean(llB);
        double obsEceA = AdaptiveBinningEce.evaluate(probsA, outcomes, numBins).adaptiveEce();
        double obsEceB = AdaptiveBinningEce.evaluate(probsB, outcomes, numBins).adaptiveEce();

        DeterministicRng rng = new DeterministicRng(seed);
        double[] brierDiffs = new double[bootstrapIters];
        double[] llDiffs = new double[bootstrapIters];
        double[] eceDiffs = new double[bootstrapIters];
        double[] pASamp = new double[n];
        double[] pBSamp = new double[n];
        double[] ySamp = new double[n];

        for (int it = 0; it < bootstrapIters; it++) {
            double bSum = 0.0;
            double lSum = 0.0;
            for (int i = 0; i < n; i++) {
                int idx = rng.nextInt(n);
                pASamp[i] = probsA[idx];
                pBSamp[i] = probsB[idx];
                ySamp[i] = outcomes[idx];
                bSum += brierA[idx] - brierB[idx];
                lSum += llA[idx] - llB[idx];
            }
            brierDiffs[it] = bSum / n;
            llDiffs[it] = lSum / n;
            double ea = AdaptiveBinningEce.evaluate(pASamp, ySamp, numBins).adaptiveEce();
            double eb = AdaptiveBinningEce.evaluate(pBSamp, ySamp, numBins).adaptiveEce();
            eceDiffs[it] = ea - eb;
        }

        return new ComparisonReport(
                summarizeDelta("brier_score", obsBrierA, obsBrierB, brierDiffs, alpha),
                summarizeDelta("log_loss", obsLlA, obsLlB, llDiffs, alpha),
                summarizeDelta("adaptive_ece", obsEceA, obsEceB, eceDiffs, alpha),
                n,
                bootstrapIters);
    }

    private static MetricDelta summarizeDelta(
            String name, double valA, double valB, double[] diffs, double alpha) {
        double[] sorted = diffs.clone();
        java.util.Arrays.sort(sorted);
        double lo = DescriptiveStats.percentileSorted(sorted, 100.0 * (0.5 * alpha));
        double hi = DescriptiveStats.percentileSorted(sorted, 100.0 * (1.0 - 0.5 * alpha));
        boolean sig = lo > 0.0 || hi < 0.0;
        return new MetricDelta(name, valA, valB, valA - valB, lo, hi, sig);
    }
}
