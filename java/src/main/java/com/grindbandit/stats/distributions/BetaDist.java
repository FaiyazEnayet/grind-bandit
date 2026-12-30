package com.grindbandit.stats.distributions;

import com.grindbandit.math.special.SpecialFunctions;
import java.util.Random;

/** Beta distribution on (0, 1) with shape parameters alpha and beta. */
public final class BetaDist implements ContinuousDistribution {
    private final double alpha;
    private final double beta;
    private final double logB;

    public BetaDist(double alpha, double beta) {
        if (alpha <= 0.0 || beta <= 0.0) throw new IllegalArgumentException("alpha/beta must be positive");
        this.alpha = alpha;
        this.beta = beta;
        this.logB = SpecialFunctions.logBeta(alpha, beta);
    }

    @Override public double pdf(double x) { return (x <= 0.0 || x >= 1.0) ? 0.0 : Math.exp(logPdf(x)); }
    @Override public double logPdf(double x) {
        if (x <= 0.0 || x >= 1.0) return Double.NEGATIVE_INFINITY;
        return (alpha - 1.0) * Math.log(x) + (beta - 1.0) * Math.log(1.0 - x) - logB;
    }
    @Override public double cdf(double x) {
        if (x <= 0.0) return 0.0;
        if (x >= 1.0) return 1.0;
        int steps = 200;
        double h = x / steps;
        double sum = 0.5 * (pdf(1e-9) + pdf(Math.min(1.0 - 1e-9, x)));
        for (int i = 1; i < steps; i++) sum += pdf(i * h);
        return Math.max(0.0, Math.min(1.0, sum * h));
    }
    @Override public double mean() { return alpha / (alpha + beta); }
    @Override public double variance() {
        double s = alpha + beta;
        return (alpha * beta) / (s * s * (s + 1.0));
    }
    @Override public double sample(Random rng) {
        double x = sampleGamma(alpha, rng);
        double y = sampleGamma(beta, rng);
        return (x + y) > 0.0 ? x / (x + y) : 0.5;
    }

    private static double sampleGamma(double shape, Random rng) {
        if (shape < 1.0) {
            return sampleGamma(shape + 1.0, rng) * Math.pow(Math.max(1e-12, rng.nextDouble()), 1.0 / shape);
        }
        double d = shape - 1.0 / 3.0;
        double c = 1.0 / Math.sqrt(9.0 * d);
        while (true) {
            double x, v;
            do { x = rng.nextGaussian(); v = 1.0 + c * x; } while (v <= 0.0);
            v = v * v * v;
            double u = rng.nextDouble();
            if (u < 1.0 - 0.0331 * x * x * x * x) return d * v;
            if (Math.log(u) < 0.5 * x * x + d * (1.0 - v + Math.log(v))) return d * v;
        }
    }
}
