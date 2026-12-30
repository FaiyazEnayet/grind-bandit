package com.grindbandit.ope;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import java.util.Arrays;

/**
 * Propensity overlap, common-support, and importance-weight tail diagnostics.
 */
public final class OverlapDiagnostics {

    public record OverlapReport(
            int count,
            double minLoggingPropensity,
            double p01LoggingPropensity,
            double p05LoggingPropensity,
            double maxWeight,
            double p95Weight,
            double p99Weight,
            double kishEss,
            double essFraction,
            double zeroSupportRate,
            double topOnePercentWeightShare,
            boolean healthy) {
    }

    private OverlapDiagnostics() {
    }

    public static OverlapReport analyze(double[] loggingProps, double[] targetProps) {
        MathGuards.requireSameLength(loggingProps, targetProps, "loggingProps", "targetProps");
        int n = loggingProps.length;
        double[] sortedLogP = loggingProps.clone();
        double[] weights = new double[n];
        int zeroSupport = 0;
        double weightSum = 0.0;
        for (int i = 0; i < n; i++) {
            double lp = MathGuards.requireOpenUnitLeft(loggingProps[i], "loggingProps[" + i + "]");
            double tp = MathGuards.requireProbability(targetProps[i], "targetProps[" + i + "]");
            double w = tp / lp;
            weights[i] = w;
            weightSum += w;
            if (tp == 0.0) {
                zeroSupport++;
            }
        }
        Arrays.sort(sortedLogP);
        double[] sortedW = weights.clone();
        Arrays.sort(sortedW);

        double ess = weightSum > 0.0 ? DescriptiveStats.kishEss(weights) : 0.0;
        double essFrac = ess / n;
        int topK = Math.max(1, (int) Math.ceil(0.01 * n));
        double topSum = 0.0;
        for (int i = n - topK; i < n; i++) {
            topSum += sortedW[i];
        }
        double topShare = weightSum > 0.0 ? topSum / weightSum : 0.0;
        boolean healthy = essFrac >= 0.25 && sortedLogP[0] >= 0.01 && topShare <= 0.20;

        return new OverlapReport(
                n,
                sortedLogP[0],
                DescriptiveStats.percentileSorted(sortedLogP, 1.0),
                DescriptiveStats.percentileSorted(sortedLogP, 5.0),
                sortedW[n - 1],
                DescriptiveStats.percentileSorted(sortedW, 95.0),
                DescriptiveStats.percentileSorted(sortedW, 99.0),
                ess,
                essFrac,
                (double) zeroSupport / n,
                topShare,
                healthy);
    }

    /**
     * Computes effective weight truncation bias-variance curve over candidate caps.
     */
    public static double[][] clippingCurve(double[] weights, double[] rewards, double[] caps) {
        MathGuards.requireSameLength(weights, rewards, "weights", "rewards");
        MathGuards.requireNonEmpty(caps, "caps");
        double[][] out = new double[caps.length][4]; // [cap, ips, se, ess]
        for (int c = 0; c < caps.length; c++) {
            double cap = MathGuards.requirePositive(caps[c], "caps[" + c + "]");
            double[] terms = new double[weights.length];
            double[] cw = new double[weights.length];
            for (int i = 0; i < weights.length; i++) {
                cw[i] = Math.min(cap, weights[i]);
                terms[i] = cw[i] * rewards[i];
            }
            DescriptiveStats.MeanAndSe stats = DescriptiveStats.meanAndSe(terms);
            out[c][0] = cap;
            out[c][1] = stats.mean();
            out[c][2] = stats.standardError() == null ? 0.0 : stats.standardError();
            out[c][3] = VectorOps.sum(cw) > 0.0 ? DescriptiveStats.kishEss(cw) : 0.0;
        }
        return out;
    }
}
