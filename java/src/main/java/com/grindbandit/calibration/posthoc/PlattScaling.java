package com.grindbandit.calibration.posthoc;

/**
 * Platt scaling calibrator fitting p = sigmoid(a * score + b) via L2-regularized
 * gradient descent on binary cross-entropy.
 */
public final class PlattScaling {

    private double slope = 1.0;
    private double intercept = 0.0;

    public void fit(double[] scores, double[] labels, double lr, int epochs, double l2) {
        int n = scores.length;
        if (n == 0 || labels.length != n) {
            throw new IllegalArgumentException("Scores and labels must match and be non-empty");
        }
        double a = 1.0;
        double b = 0.0;
        for (int ep = 0; ep < epochs; ep++) {
            double ga = 0.0;
            double gb = 0.0;
            for (int i = 0; i < n; i++) {
                double p = sigmoid(a * scores[i] + b);
                double err = p - labels[i];
                ga += err * scores[i];
                gb += err;
            }
            a -= lr * (ga / n + l2 * a);
            b -= lr * (gb / n);
        }
        this.slope = a;
        this.intercept = b;
    }

    public double predict(double score) {
        return sigmoid(slope * score + intercept);
    }

    public double slope() { return slope; }
    public double intercept() { return intercept; }

    private static double sigmoid(double z) {
        if (z >= 0.0) {
            double e = Math.exp(-z);
            return 1.0 / (1.0 + e);
        }
        double e = Math.exp(z);
        return e / (1.0 + e);
    }
}
