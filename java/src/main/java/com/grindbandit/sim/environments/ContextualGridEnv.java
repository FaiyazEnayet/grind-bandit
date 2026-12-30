package com.grindbandit.sim.environments;

import java.util.Random;

/**
 * Deterministic seeded contextual bandit environment with linear-logistic
 * reward probabilities across configurable context dimensions and arms.
 */
public final class ContextualGridEnv {

    private final int numActions;
    private final int dim;
    private final double[][] trueWeights;
    private final double[] biases;
    private final Random rng;

    public ContextualGridEnv(int numActions, int dim, long seed) {
        this.numActions = numActions;
        this.dim = dim;
        this.rng = new Random(seed);
        this.trueWeights = new double[numActions][dim];
        this.biases = new double[numActions];
        for (int a = 0; a < numActions; a++) {
            biases[a] = -0.2 + 0.15 * a;
            for (int d = 0; d < dim; d++) {
                trueWeights[a][d] = rng.nextGaussian() * 0.8;
            }
        }
    }

    public double[] sampleContext() {
        double[] x = new double[dim];
        for (int d = 0; d < dim; d++) {
            x[d] = rng.nextGaussian();
        }
        return x;
    }

    public double rewardProbability(double[] context, int action) {
        double z = biases[action];
        for (int d = 0; d < dim; d++) {
            z += trueWeights[action][d] * context[d];
        }
        return 1.0 / (1.0 + Math.exp(-z));
    }

    public double sampleReward(double[] context, int action) {
        return rng.nextDouble() < rewardProbability(context, action) ? 1.0 : 0.0;
    }

    public int optimalAction(double[] context) {
        int best = 0;
        double bestP = rewardProbability(context, 0);
        for (int a = 1; a < numActions; a++) {
            double p = rewardProbability(context, a);
            if (p > bestP) {
                bestP = p;
                best = a;
            }
        }
        return best;
    }

    public double optimalRewardProbability(double[] context) {
        return rewardProbability(context, optimalAction(context));
    }

    public int numActions() { return numActions; }
    public int dim() { return dim; }
}
