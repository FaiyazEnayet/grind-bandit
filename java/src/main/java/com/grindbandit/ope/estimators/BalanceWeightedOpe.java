package com.grindbandit.ope.estimators;

/**
 * Minimax-style balance-weighted off-policy evaluation that solves for
 * non-negative sample weights matching target policy feature expectations
 * while penalizing weight variance.
 */
public final class BalanceWeightedOpe {

    public static final class Result {
        public final double estimate;
        public final double effectiveSampleSize;
        public final double maxImbalance;
        public final double[] weights;

        public Result(double estimate, double effectiveSampleSize, double maxImbalance, double[] weights) {
            this.estimate = estimate;
            this.effectiveSampleSize = effectiveSampleSize;
            this.maxImbalance = maxImbalance;
            this.weights = weights;
        }
    }

    private BalanceWeightedOpe() {}

    public static Result estimate(int[] actions, double[] rewards, double[] loggedProbs,
                                  double[][] targetProbs, double[][] features, double lr, int steps) {
        int n = rewards.length;
        int d = features[0].length;
        double[] weights = new double[n];
        double[] targetMean = new double[d];

        for (int i = 0; i < n; i++) {
            int a = actions[i];
            double w = targetProbs[i][a] / Math.max(1e-12, loggedProbs[i]);
            weights[i] = w;
            for (int j = 0; j < d; j++) {
                targetMean[j] += w * features[i][j];
            }
        }
        double sumW = 0.0;
        for (double w : weights) sumW += w;
        if (sumW > 1e-15) {
            for (int i = 0; i < n; i++) weights[i] /= sumW;
            for (int j = 0; j < d; j++) targetMean[j] /= sumW;
        }

        double[] grad = new double[n];
        for (int iter = 0; iter < steps; iter++) {
            double[] diff = new double[d];
            for (int j = 0; j < d; j++) {
                double cur = 0.0;
                for (int i = 0; i < n; i++) cur += weights[i] * features[i][j];
                diff[j] = cur - targetMean[j];
            }
            double s = 0.0;
            for (int i = 0; i < n; i++) {
                double g = 0.0;
                for (int j = 0; j < d; j++) g += diff[j] * features[i][j];
                grad[i] = g + 1e-3 * (weights[i] - 1.0 / n);
                weights[i] = Math.max(0.0, weights[i] - lr * grad[i]);
                s += weights[i];
            }
            if (s > 1e-15) {
                for (int i = 0; i < n; i++) weights[i] /= s;
            }
        }

        double est = 0.0;
        double w2 = 0.0;
        for (int i = 0; i < n; i++) {
            est += weights[i] * rewards[i];
            w2 += weights[i] * weights[i];
        }
        double maxImb = 0.0;
        for (int j = 0; j < d; j++) {
            double cur = 0.0;
            for (int i = 0; i < n; i++) cur += weights[i] * features[i][j];
            maxImb = Math.max(maxImb, Math.abs(cur - targetMean[j]));
        }
        double ess = w2 <= 1e-15 ? 0.0 : 1.0 / w2;
        return new Result(est, ess, maxImb, weights);
    }
}
