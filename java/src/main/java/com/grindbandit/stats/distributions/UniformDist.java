package com.grindbandit.stats.distributions;

import java.util.Random;

/** Continuous Uniform distribution on [a, b]. */
public final class UniformDist implements ContinuousDistribution {
    private final double a;
    private final double b;

    public UniformDist(double a, double b) {
        if (b <= a) throw new IllegalArgumentException("b must be > a");
        this.a = a;
        this.b = b;
    }

    @Override public double pdf(double x) { return (x >= a && x <= b) ? 1.0 / (b - a) : 0.0; }
    @Override public double logPdf(double x) { return (x >= a && x <= b) ? -Math.log(b - a) : Double.NEGATIVE_INFINITY; }
    @Override public double cdf(double x) {
        if (x <= a) return 0.0;
        if (x >= b) return 1.0;
        return (x - a) / (b - a);
    }
    @Override public double mean() { return 0.5 * (a + b); }
    @Override public double variance() { double w = b - a; return (w * w) / 12.0; }
    @Override public double sample(Random rng) { return a + rng.nextDouble() * (b - a); }
    public double quantile(double p) { return a + Math.max(0.0, Math.min(1.0, p)) * (b - a); }
}
