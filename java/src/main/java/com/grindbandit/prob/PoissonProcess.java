package com.grindbandit.prob;

import java.util.Random;

/**
 * Homogeneous Poisson arrival process simulator and inter-arrival rate
 * estimator for event-driven bandit replays.
 */
public final class PoissonProcess {

    private final double rateLambda;

    public PoissonProcess(double rateLambda) {
        if (rateLambda <= 0.0) {
            throw new IllegalArgumentException("rateLambda must be positive");
        }
        this.rateLambda = rateLambda;
    }

    public int sampleCount(double duration, Random rng) {
        double mean = rateLambda * Math.max(0.0, duration);
        double limit = Math.exp(-mean);
        int k = 0;
        double p = 1.0;
        do {
            k++;
            p *= rng.nextDouble();
        } while (p > limit);
        return k - 1;
    }

    public double[] sampleArrivalTimes(int count, Random rng) {
        double[] times = new double[count];
        double current = 0.0;
        for (int i = 0; i < count; i++) {
            double u = Math.max(1e-12, rng.nextDouble());
            current += -Math.log(u) / rateLambda;
            times[i] = current;
        }
        return times;
    }

    public double rate() {
        return rateLambda;
    }
}
