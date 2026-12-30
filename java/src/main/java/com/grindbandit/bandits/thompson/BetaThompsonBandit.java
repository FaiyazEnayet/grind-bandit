package com.grindbandit.bandits.thompson;

import java.util.Random;

/**
 * Conjugate Beta-Bernoulli Thompson Sampling bandit using Marsaglia-Tsang
 * Gamma sampling for exact posterior draws.
 */
public final class BetaThompsonBandit {

    private final double[] alpha;
    private final double[] beta;
    private final Random rng;

    public BetaThompsonBandit(int numActions, double priorAlpha, double priorBeta, long seed) {
        this.alpha = new double[numActions];
        this.beta = new double[numActions];
        this.rng = new Random(seed);
        for (int i = 0; i < numActions; i++) {
            this.alpha[i] = Math.max(1e-3, priorAlpha);
            this.beta[i] = Math.max(1e-3, priorBeta);
        }
    }

    public int selectAction() {
        int best = 0;
        double bestSample = sampleBeta(alpha[0], beta[0]);
        for (int a = 1; a < alpha.length; a++) {
            double s = sampleBeta(alpha[a], beta[a]);
            if (s > bestSample) {
                bestSample = s;
                best = a;
            }
        }
        return best;
    }

    public void update(int action, boolean reward) {
        if (reward) alpha[action] += 1.0;
        else beta[action] += 1.0;
    }

    public double posteriorMean(int action) {
        return alpha[action] / (alpha[action] + beta[action]);
    }

    private double sampleBeta(double a, double b) {
        double x = sampleGamma(a);
        double y = sampleGamma(b);
        return x / (x + y);
    }

    private double sampleGamma(double shape) {
        if (shape < 1.0) {
            return sampleGamma(shape + 1.0) * Math.pow(Math.max(1e-12, rng.nextDouble()), 1.0 / shape);
        }
        double d = shape - 1.0 / 3.0;
        double c = 1.0 / Math.sqrt(9.0 * d);
        while (true) {
            double x = rng.nextGaussian();
            double v = 1.0 + c * x;
            if (v <= 0.0) continue;
            v = v * v * v;
            double u = rng.nextDouble();
            if (u < 1.0 - 0.0331 * x * x * x * x) return d * v;
            if (Math.log(Math.max(1e-12, u)) < 0.5 * x * x + d * (1.0 - v + Math.log(v))) return d * v;
        }
    }
}
