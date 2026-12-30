package com.grindbandit.bayesian;

/**
 * Bayesian Model Averaging (BMA) combining log-likelihood evidence scores
 * into calibrated posterior model weights and ensemble predictions.
 */
public final class BayesianModelAveraging {

    private final double[] weights;

    public BayesianModelAveraging(double[] logEvidences) {
        int n = logEvidences.length;
        double max = Double.NEGATIVE_INFINITY;
        for (double le : logEvidences) {
            if (le > max) max = le;
        }
        double sum = 0.0;
        this.weights = new double[n];
        for (int i = 0; i < n; i++) {
            weights[i] = Math.exp(logEvidences[i] - max);
            sum += weights[i];
        }
        for (int i = 0; i < n; i++) {
            weights[i] /= sum;
        }
    }

    public double predict(double[] modelPredictions) {
        double sum = 0.0;
        for (int i = 0; i < weights.length; i++) {
            sum += weights[i] * modelPredictions[i];
        }
        return sum;
    }

    public double[] getWeights() {
        return weights.clone();
    }
}
