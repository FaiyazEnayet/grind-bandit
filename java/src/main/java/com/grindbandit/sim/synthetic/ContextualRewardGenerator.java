package com.grindbandit.sim.synthetic;

import java.util.Random;

/**
 * Generates synthetic contextual reward surfaces (linear, quadratic, and
 * sinusoidal) with configurable Gaussian or Bernoulli observation noise.
 */
public final class ContextualRewardGenerator {

    public enum Surface {
        LINEAR,
        QUADRATIC,
        SINUSOIDAL
    }

    private final Surface surface;
    private final int numActions;
    private final int dim;
    private final double[][] weights;
    private final Random rng;

    public ContextualRewardGenerator(Surface surface, int numActions, int dim, long seed) {
        this.surface = surface;
        this.numActions = numActions;
        this.dim = dim;
        this.rng = new Random(seed);
        this.weights = new double[numActions][dim];
        for (int a = 0; a < numActions; a++) {
            for (int d = 0; d < dim; d++) {
                weights[a][d] = rng.nextGaussian();
            }
        }
    }

    public double expectedReward(double[] context, int action) {
        double dot = 0.0;
        for (int d = 0; d < dim; d++) dot += weights[action][d] * context[d];
        return switch (surface) {
            case LINEAR -> dot;
            case QUADRATIC -> dot + 0.25 * dot * dot;
            case SINUSOIDAL -> Math.sin(dot);
        };
    }

    public double sampleContinuous(double[] context, int action, double noiseStd) {
        return expectedReward(context, action) + noiseStd * rng.nextGaussian();
    }

    public double sampleBinary(double[] context, int action) {
        double p = 1.0 / (1.0 + Math.exp(-expectedReward(context, action)));
        return rng.nextDouble() < p ? 1.0 : 0.0;
    }

    public int numActions() { return numActions; }
}
