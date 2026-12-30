package com.grindbandit.causal;

import java.util.Arrays;

/**
 * Abadie-Diamond-Hainmueller Synthetic Control estimator using projected
 * gradient descent on the probability simplex to match pre-treatment outcomes.
 */
public final class SyntheticControlEstimator {

    public static final class SyntheticControlResult {
        public final double[] donorWeights;
        public final double[] syntheticSeries;
        public final double[] gapSeries;
        public final double preRmspe;
        public final double postRmspe;
        public final double postMeanEffect;
        public final int prePeriods;

        public SyntheticControlResult(
                double[] donorWeights,
                double[] syntheticSeries,
                double[] gapSeries,
                double preRmspe,
                double postRmspe,
                double postMeanEffect,
                int prePeriods) {
            this.donorWeights = donorWeights;
            this.syntheticSeries = syntheticSeries;
            this.gapSeries = gapSeries;
            this.preRmspe = preRmspe;
            this.postRmspe = postRmspe;
            this.postMeanEffect = postMeanEffect;
            this.prePeriods = prePeriods;
        }

        public double rmspeRatio() {
            return preRmspe > 1e-12 ? postRmspe / preRmspe : Double.POSITIVE_INFINITY;
        }
    }

    private SyntheticControlEstimator() {}

    public static SyntheticControlResult fit(
            double[] treatedSeries,
            double[][] donorMatrix,
            int prePeriods,
            int maxIterations,
            double learningRate) {
        int tLen = treatedSeries.length;
        int nDonors = donorMatrix.length;
        if (nDonors == 0 || prePeriods <= 0 || prePeriods >= tLen) {
            throw new IllegalArgumentException("Invalid treatedSeries/donorMatrix dimensions");
        }

        double[] weights = new double[nDonors];
        Arrays.fill(weights, 1.0 / nDonors);
        double[] grad = new double[nDonors];

        for (int iter = 0; iter < maxIterations; iter++) {
            Arrays.fill(grad, 0.0);
            for (int t = 0; t < prePeriods; t++) {
                double pred = 0.0;
                for (int j = 0; j < nDonors; j++) {
                    pred += weights[j] * donorMatrix[j][t];
                }
                double err = pred - treatedSeries[t];
                for (int j = 0; j < nDonors; j++) {
                    grad[j] += 2.0 * err * donorMatrix[j][t];
                }
            }
            double step = learningRate / Math.sqrt(1.0 + iter * 0.05);
            double[] next = new double[nDonors];
            for (int j = 0; j < nDonors; j++) {
                next[j] = weights[j] - step * (grad[j] / prePeriods);
            }
            weights = projectOntoSimplex(next);
        }

        double[] synthetic = new double[tLen];
        double[] gaps = new double[tLen];
        double preSq = 0.0;
        double postSq = 0.0;
        double postSum = 0.0;
        int postCount = tLen - prePeriods;

        for (int t = 0; t < tLen; t++) {
            double syn = 0.0;
            for (int j = 0; j < nDonors; j++) {
                syn += weights[j] * donorMatrix[j][t];
            }
            synthetic[t] = syn;
            gaps[t] = treatedSeries[t] - syn;
            if (t < prePeriods) {
                preSq += gaps[t] * gaps[t];
            } else {
                postSq += gaps[t] * gaps[t];
                postSum += gaps[t];
            }
        }

        double preRmspe = Math.sqrt(preSq / prePeriods);
        double postRmspe = Math.sqrt(postSq / postCount);
        double postMean = postSum / postCount;
        return new SyntheticControlResult(weights, synthetic, gaps, preRmspe, postRmspe, postMean, prePeriods);
    }

    public static double[] projectOntoSimplex(double[] v) {
        int n = v.length;
        double[] sorted = v.clone();
        Arrays.sort(sorted);
        double cumSum = 0.0;
        double theta = 0.0;
        for (int i = n - 1; i >= 0; i--) {
            cumSum += sorted[i];
            int k = n - i;
            double candidate = (cumSum - 1.0) / k;
            if (sorted[i] - candidate > 0.0) {
                theta = candidate;
            }
        }
        double[] proj = new double[n];
        for (int i = 0; i < n; i++) {
            proj[i] = Math.max(0.0, v[i] - theta);
        }
        return proj;
    }
}
