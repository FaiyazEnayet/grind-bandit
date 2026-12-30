package com.grindbandit.prob;

import java.util.Random;

/**
 * Self-normalized importance sampling and Effective Sample Size (ESS)
 * utilities for Monte Carlo expectation estimation.
 */
public final class ImportanceSampler {

    public static final class Estimate {
        public final double value;
        public final double ess;
        public final double maxNormalizedWeight;

        public Estimate(double value, double ess, double maxNormalizedWeight) {
            this.value = value;
            this.ess = ess;
            this.maxNormalizedWeight = maxNormalizedWeight;
        }
    }

    private ImportanceSampler() {}

    public static Estimate estimateSelfNormalized(double[] values, double[] unnormalizedWeights) {
        int n = values.length;
        double sumW = 0.0;
        for (double w : unnormalizedWeights) sumW += w;
        if (sumW <= 1e-15) {
            return new Estimate(0.0, 0.0, 0.0);
        }
        double weighted = 0.0;
        double sumNormSq = 0.0;
        double maxNorm = 0.0;
        for (int i = 0; i < n; i++) {
            double nw = unnormalizedWeights[i] / sumW;
            weighted += nw * values[i];
            sumNormSq += nw * nw;
            if (nw > maxNorm) maxNorm = nw;
        }
        double ess = sumNormSq > 1e-15 ? 1.0 / sumNormSq : 0.0;
        return new Estimate(weighted, ess, maxNorm);
    }

    public static int[] systematicResample(double[] normalizedWeights, Random rng) {
        int n = normalizedWeights.length;
        int[] indices = new int[n];
        double u0 = rng.nextDouble() / n;
        double cdf = normalizedWeights[0];
        int j = 0;
        for (int i = 0; i < n; i++) {
            double u = u0 + (double) i / n;
            while (u > cdf && j < n - 1) {
                j++;
                cdf += normalizedWeights[j];
            }
            indices[i] = j;
        }
        return indices;
    }
}
