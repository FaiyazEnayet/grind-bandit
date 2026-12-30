package com.grindbandit.privacy;

import java.util.Random;

/**
 * Differentially private histogram mechanism adding calibrated Laplace noise
 * to disjoint count buckets and optionally post-processing to non-negative sums.
 */
public final class HistogramDpMechanism {

    private HistogramDpMechanism() {}

    public static double[] privatizeCounts(int[] counts, double epsilon, boolean nonNegative, Random rng) {
        double[] out = new double[counts.length];
        for (int i = 0; i < counts.length; i++) {
            double noisy = counts[i] + DifferentialPrivacyNoise.laplaceNoise(1.0, epsilon, rng);
            out[i] = nonNegative ? Math.max(0.0, noisy) : noisy;
        }
        return out;
    }

    public static double[] privatizeDistribution(int[] counts, double epsilon, Random rng) {
        double[] noisy = privatizeCounts(counts, epsilon, true, rng);
        double sum = 0.0;
        for (double v : noisy) sum += v;
        if (sum <= 1e-12) {
            double uni = 1.0 / counts.length;
            for (int i = 0; i < noisy.length; i++) noisy[i] = uni;
            return noisy;
        }
        for (int i = 0; i < noisy.length; i++) noisy[i] /= sum;
        return noisy;
    }
}
