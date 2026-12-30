package com.grindbandit.bandits.contextual;

import java.util.Random;

/**
 * Online linear contextual bandit using randomized ensemble cover policies
 * with inverse-gap exploration smoothing.
 */
public final class OnlineCoverBandit {

    private final int numArms;
    private final int dim;
    private final int ensembleSize;
    private final double learningRate;
    private final double minProb;
    private final double[][][] weights;
    private final Random rng;

    public OnlineCoverBandit(
            int numArms, int dim, int ensembleSize, double learningRate, double minProb, long seed) {
        this.numArms = numArms;
        this.dim = dim;
        this.ensembleSize = Math.max(1, ensembleSize);
        this.learningRate = learningRate;
        this.minProb = Math.max(1e-4, Math.min(1.0 / numArms, minProb));
        this.weights = new double[this.ensembleSize][numArms][dim];
        this.rng = new Random(seed);
    }

    public double[] actionProbabilities(double[] context) {
        double[] probs = new double[numArms];
        for (int m = 0; m < ensembleSize; m++) {
            int best = argmaxModel(m, context);
            probs[best] += 1.0 / ensembleSize;
        }
        double total = 0.0;
        for (int a = 0; a < numArms; a++) {
            probs[a] = Math.max(minProb, probs[a]);
            total += probs[a];
        }
        for (int a = 0; a < numArms; a++) {
            probs[a] /= total;
        }
        return probs;
    }

    public int selectArm(double[] context) {
        double[] probs = actionProbabilities(context);
        double u = rng.nextDouble();
        double cdf = 0.0;
        for (int a = 0; a < numArms; a++) {
            cdf += probs[a];
            if (u <= cdf) {
                return a;
            }
        }
        return numArms - 1;
    }

    public void update(double[] context, int chosenArm, double reward, double propensity) {
        double iw = 1.0 / Math.max(minProb, propensity);
        for (int m = 0; m < ensembleSize; m++) {
            double pred = dot(weights[m][chosenArm], context);
            double grad = (pred - reward) * iw;
            for (int d = 0; d < dim; d++) {
                weights[m][chosenArm][d] -= learningRate * grad * context[d];
            }
        }
    }

    private int argmaxModel(int modelIdx, double[] context) {
        int best = 0;
        double bestVal = Double.NEGATIVE_INFINITY;
        for (int a = 0; a < numArms; a++) {
            double v = dot(weights[modelIdx][a], context);
            if (v > bestVal) {
                bestVal = v;
                best = a;
            }
        }
        return best;
    }

    private static double dot(double[] a, double[] b) {
        double s = 0.0;
        for (int i = 0; i < a.length; i++) {
            s += a[i] * b[i];
        }
        return s;
    }
}
