package com.grindbandit.bandits.contextual.ext;

import java.util.Random;

/**
 * Compact single-hidden-layer MLP contextual bandit with epsilon-greedy
 * exploration and online SGD updates for nonlinear reward surfaces.
 */
public final class NeuralBanditMlp {

    private final int inputDim;
    private final int hiddenDim;
    private final int numActions;
    private final double epsilon;
    private final double lr;
    private final double[][] w1;
    private final double[] b1;
    private final double[][] w2;
    private final double[] b2;
    private final Random rng;

    public NeuralBanditMlp(int inputDim, int hiddenDim, int numActions, double epsilon, double lr, long seed) {
        this.inputDim = inputDim;
        this.hiddenDim = hiddenDim;
        this.numActions = numActions;
        this.epsilon = epsilon;
        this.lr = lr;
        this.rng = new Random(seed);
        this.w1 = new double[hiddenDim][inputDim];
        this.b1 = new double[hiddenDim];
        this.w2 = new double[numActions][hiddenDim];
        this.b2 = new double[numActions];
        double s1 = Math.sqrt(1.0 / Math.max(1, inputDim));
        double s2 = Math.sqrt(1.0 / Math.max(1, hiddenDim));
        for (int h = 0; h < hiddenDim; h++) {
            for (int d = 0; d < inputDim; d++) w1[h][d] = rng.nextGaussian() * s1;
        }
        for (int a = 0; a < numActions; a++) {
            for (int h = 0; h < hiddenDim; h++) w2[a][h] = rng.nextGaussian() * s2;
        }
    }

    public double[] predict(double[] x) {
        double[] h = forwardHidden(x);
        double[] out = new double[numActions];
        for (int a = 0; a < numActions; a++) {
            double s = b2[a];
            for (int j = 0; j < hiddenDim; j++) s += w2[a][j] * h[j];
            out[a] = s;
        }
        return out;
    }

    public int selectAction(double[] x) {
        if (rng.nextDouble() < epsilon) return rng.nextInt(numActions);
        double[] q = predict(x);
        int best = 0;
        for (int a = 1; a < numActions; a++) {
            if (q[a] > q[best]) best = a;
        }
        return best;
    }

    public void update(double[] x, int action, double reward) {
        double[] h = forwardHidden(x);
        double pred = b2[action];
        for (int j = 0; j < hiddenDim; j++) pred += w2[action][j] * h[j];
        double err = pred - reward;

        double[] dH = new double[hiddenDim];
        for (int j = 0; j < hiddenDim; j++) {
            dH[j] = err * w2[action][j];
            w2[action][j] -= lr * err * h[j];
        }
        b2[action] -= lr * err;
        for (int j = 0; j < hiddenDim; j++) {
            if (h[j] <= 0.0) continue;
            for (int d = 0; d < inputDim; d++) {
                w1[j][d] -= lr * dH[j] * x[d];
            }
            b1[j] -= lr * dH[j];
        }
    }

    private double[] forwardHidden(double[] x) {
        double[] h = new double[hiddenDim];
        for (int j = 0; j < hiddenDim; j++) {
            double s = b1[j];
            for (int d = 0; d < inputDim; d++) s += w1[j][d] * x[d];
            h[j] = Math.max(0.0, s);
        }
        return h;
    }
}
