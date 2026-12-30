package com.grindbandit.experiment;

import java.util.Arrays;

/**
 * Variance reduction estimators for Monte Carlo and offline policy evaluation:
 * antithetic pairing, control variates, and stratified weighted means.
 */
public final class VarianceReductionSuite {

    public static final class ControlVariateResult {
        public final double rawEstimate;
        public final double adjustedEstimate;
        public final double beta;
        public final double rawVariance;
        public final double adjustedVariance;

        public ControlVariateResult(
                double rawEstimate,
                double adjustedEstimate,
                double beta,
                double rawVariance,
                double adjustedVariance) {
            this.rawEstimate = rawEstimate;
            this.adjustedEstimate = adjustedEstimate;
            this.beta = beta;
            this.rawVariance = rawVariance;
            this.adjustedVariance = adjustedVariance;
        }

        public double reductionFactor() {
            return adjustedVariance > 1e-12 ? rawVariance / adjustedVariance : 1.0;
        }
    }

    private VarianceReductionSuite() {}

    public static ControlVariateResult controlVariate(
            double[] samples, double[] auxiliary, double knownAuxiliaryMean) {
        int n = samples.length;
        if (n < 2 || auxiliary.length != n) {
            throw new IllegalArgumentException("Arrays must have equal length >= 2");
        }
        double meanY = mean(samples);
        double meanZ = mean(auxiliary);
        double cov = 0.0;
        double varZ = 0.0;
        double varY = 0.0;
        for (int i = 0; i < n; i++) {
            double dy = samples[i] - meanY;
            double dz = auxiliary[i] - meanZ;
            cov += dy * dz;
            varZ += dz * dz;
            varY += dy * dy;
        }
        cov /= (n - 1);
        varZ /= (n - 1);
        varY /= (n - 1);

        double beta = varZ > 1e-12 ? cov / varZ : 0.0;
        double[] adj = new double[n];
        for (int i = 0; i < n; i++) {
            adj[i] = samples[i] - beta * (auxiliary[i] - knownAuxiliaryMean);
        }
        double adjMean = mean(adj);
        double adjVar = 0.0;
        for (double v : adj) {
            double d = v - adjMean;
            adjVar += d * d;
        }
        adjVar /= (n - 1);
        return new ControlVariateResult(meanY, adjMean, beta, varY, adjVar);
    }

    public static double antitheticMean(double[] forwardSamples, double[] mirroredSamples) {
        int n = Math.min(forwardSamples.length, mirroredSamples.length);
        if (n == 0) return 0.0;
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            sum += 0.5 * (forwardSamples[i] + mirroredSamples[i]);
        }
        return sum / n;
    }

    public static double stratifiedMean(double[][] strataValues, double[] strataWeights) {
        int k = strataValues.length;
        if (k == 0 || strataWeights.length != k) {
            throw new IllegalArgumentException("Strata values and weights must match");
        }
        double wSum = Arrays.stream(strataWeights).sum();
        double estimate = 0.0;
        for (int i = 0; i < k; i++) {
            if (strataValues[i].length > 0) {
                estimate += (strataWeights[i] / wSum) * mean(strataValues[i]);
            }
        }
        return estimate;
    }

    private static double mean(double[] v) {
        double s = 0.0;
        for (double x : v) s += x;
        return s / v.length;
    }
}
