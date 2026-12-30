package com.grindbandit.bandits.contextual.ext;

import java.util.Random;

/**
 * Diagonal Laplace-approximation logistic Thompson Sampling bandit for binary
 * contextual rewards using online Newton updates.
 */
public final class LogisticThompsonSampling {

    private final int numActions;
    private final int dim;
    private final double[][] mean;
    private final double[][] precision;
    private final Random rng;

    public LogisticThompsonSampling(int numActions, int dim, double priorPrecision, long seed) {
        this.numActions = numActions;
        this.dim = dim;
        this.mean = new double[numActions][dim];
        this.precision = new double[numActions][dim];
        this.rng = new Random(seed);
        for (int a = 0; a < numActions; a++) {
            for (int d = 0; d < dim; d++) precision[a][d] = Math.max(1e-4, priorPrecision);
        }
    }

    public int selectAction(double[] context) {
        int best = 0;
        double bestScore = Double.NEGATIVE_INFINITY;
        for (int a = 0; a < numActions; a++) {
            double z = 0.0;
            for (int d = 0; d < dim; d++) {
                double std = 1.0 / Math.sqrt(precision[a][d]);
                double wSample = mean[a][d] + std * rng.nextGaussian();
                z += wSample * context[d];
            }
            if (z > bestScore) {
                bestScore = z;
                best = a;
            }
        }
        return best;
    }

    public void update(double[] context, int action, double reward) {
        double z = 0.0;
        for (int d = 0; d < dim; d++) z += mean[action][d] * context[d];
        double p = 1.0 / (1.0 + Math.exp(-z));
        double err = p - reward;
        double hess = Math.max(1e-4, p * (1.0 - p));
        for (int d = 0; d < dim; d++) {
            double xd = context[d];
            precision[action][d] += hess * xd * xd;
            mean[action][d] -= (err * xd) / precision[action][d];
        }
    }
}
