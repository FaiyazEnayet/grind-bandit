package com.grindbandit.policies.wrappers;

/**
 * Numerically stable softmax transformation with temperature scaling and
 * entropy-target binary search for calibrating exploration spread.
 */
public final class SoftmaxTuner {

    private SoftmaxTuner() {}

    public static double[] softmax(double[] scores, double temperature) {
        double t = Math.max(1e-9, temperature);
        double max = Double.NEGATIVE_INFINITY;
        for (double s : scores) {
            if (s > max) max = s;
        }
        double[] out = new double[scores.length];
        double sum = 0.0;
        for (int i = 0; i < scores.length; i++) {
            out[i] = Math.exp((scores[i] - max) / t);
            sum += out[i];
        }
        for (int i = 0; i < scores.length; i++) out[i] /= sum;
        return out;
    }

    public static double entropy(double[] probs) {
        double h = 0.0;
        for (double p : probs) {
            if (p > 1e-15) h -= p * Math.log(p);
        }
        return h;
    }

    /**
     * Finds the temperature whose softmax distribution achieves the requested Shannon entropy.
     */
    public static double tuneTemperatureForEntropy(double[] scores, double targetEntropy) {
        double maxEntropy = Math.log(Math.max(1, scores.length));
        double target = Math.max(1e-6, Math.min(maxEntropy - 1e-6, targetEntropy));
        double lo = 1e-4;
        double hi = 100.0;
        for (int iter = 0; iter < 60; iter++) {
            double mid = 0.5 * (lo + hi);
            double h = entropy(softmax(scores, mid));
            if (h < target) lo = mid;
            else hi = mid;
        }
        return 0.5 * (lo + hi);
    }
}
