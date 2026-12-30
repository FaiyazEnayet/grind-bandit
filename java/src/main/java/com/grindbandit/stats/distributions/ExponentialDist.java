package com.grindbandit.stats.distributions;

import java.util.Random;

/** Exponential distribution parameterized by positive rate lambda. */
public final class ExponentialDist implements ContinuousDistribution {
    private final double lambda;

    public ExponentialDist(double lambda) {
        if (lambda <= 0.0) throw new IllegalArgumentException("lambda must be positive");
        this.lambda = lambda;
    }

    @Override public double pdf(double x) { return x >= 0.0 ? lambda * Math.exp(-lambda * x) : 0.0; }
    @Override public double logPdf(double x) { return x >= 0.0 ? Math.log(lambda) - lambda * x : Double.NEGATIVE_INFINITY; }
    @Override public double cdf(double x) { return x >= 0.0 ? 1.0 - Math.exp(-lambda * x) : 0.0; }
    @Override public double mean() { return 1.0 / lambda; }
    @Override public double variance() { return 1.0 / (lambda * lambda); }
    @Override public double sample(Random rng) { return -Math.log(Math.max(1e-12, rng.nextDouble())) / lambda; }
    public double quantile(double p) {
        double q = Math.max(0.0, Math.min(1.0 - 1e-15, p));
        return -Math.log(1.0 - q) / lambda;
    }
    public double rate() { return lambda; }
}
