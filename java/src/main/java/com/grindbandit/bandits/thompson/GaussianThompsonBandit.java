package com.grindbandit.bandits.thompson;

import java.util.Random;

/**
 * Normal-Normal conjugate Thompson Sampling bandit for continuous rewards
 * with known observation variance.
 */
public final class GaussianThompsonBandit {

    private final double[] mean;
    private final double[] precision;
    private final double obsPrecision;
    private final Random rng;

    public GaussianThompsonBandit(int numActions, double priorMean, double priorVar, double obsVar, long seed) {
        this.mean = new double[numActions];
        this.precision = new double[numActions];
        this.obsPrecision = 1.0 / Math.max(1e-8, obsVar);
        this.rng = new Random(seed);
        for (int i = 0; i < numActions; i++) {
            this.mean[i] = priorMean;
            this.precision[i] = 1.0 / Math.max(1e-8, priorVar);
        }
    }

    public int selectAction() {
        int best = 0;
        double bestSample = Double.NEGATIVE_INFINITY;
        for (int a = 0; a < mean.length; a++) {
            double std = 1.0 / Math.sqrt(precision[a]);
            double s = mean[a] + std * rng.nextGaussian();
            if (s > bestSample) {
                bestSample = s;
                best = a;
            }
        }
        return best;
    }

    public void update(int action, double reward) {
        double newPrec = precision[action] + obsPrecision;
        mean[action] = (precision[action] * mean[action] + obsPrecision * reward) / newPrec;
        precision[action] = newPrec;
    }

    public double posteriorMean(int action) { return mean[action]; }
    public double posteriorStd(int action) { return 1.0 / Math.sqrt(precision[action]); }
}
