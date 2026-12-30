package com.grindbandit.sim.environments;

import java.util.Random;

/**
 * Multi-arm bandit environment supporting both abrupt regime shifts and smooth
 * sinusoidal drift across rounds for evaluating non-stationary policies.
 */
public final class NonStationaryAbEnv {

    public enum Regime {
        ABRUPT,
        SINUSOIDAL
    }

    private final double[] baseMeans;
    private final double[] shiftedMeans;
    private final int switchStep;
    private final Regime regime;
    private final Random rng;
    private int step;

    public NonStationaryAbEnv(double[] baseMeans, double[] shiftedMeans, int switchStep, Regime regime, long seed) {
        this.baseMeans = baseMeans.clone();
        this.shiftedMeans = shiftedMeans.clone();
        this.switchStep = Math.max(1, switchStep);
        this.regime = regime;
        this.rng = new Random(seed);
    }

    public double meanAt(int action, int t) {
        if (regime == Regime.ABRUPT) {
            return t < switchStep ? baseMeans[action] : shiftedMeans[action];
        }
        double alpha = 0.5 * (1.0 + Math.sin(2.0 * Math.PI * t / switchStep + action * 0.7));
        return (1.0 - alpha) * baseMeans[action] + alpha * shiftedMeans[action];
    }

    public double pull(int action) {
        double p = meanAt(action, step);
        double r = rng.nextDouble() < p ? 1.0 : 0.0;
        step++;
        return r;
    }

    public double bestMeanAt(int t) {
        double best = meanAt(0, t);
        for (int a = 1; a < baseMeans.length; a++) {
            best = Math.max(best, meanAt(a, t));
        }
        return best;
    }

    public int currentStep() { return step; }
    public int numActions() { return baseMeans.length; }
}
