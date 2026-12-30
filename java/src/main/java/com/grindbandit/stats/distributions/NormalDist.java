package com.grindbandit.stats.distributions;

import com.grindbandit.math.special.SpecialFunctions;
import java.util.Random;

/** Univariate Normal (Gaussian) distribution. */
public final class NormalDist implements ContinuousDistribution {
    private final double mu;
    private final double sigma;

    public NormalDist(double mu, double sigma) {
        if (sigma <= 0.0) throw new IllegalArgumentException("sigma must be positive");
        this.mu = mu;
        this.sigma = sigma;
    }

    @Override public double pdf(double x) {
        double z = (x - mu) / sigma;
        return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2.0 * Math.PI));
    }

    @Override public double logPdf(double x) {
        double z = (x - mu) / sigma;
        return -0.5 * z * z - Math.log(sigma) - 0.5 * Math.log(2.0 * Math.PI);
    }

    @Override public double cdf(double x) {
        return SpecialFunctions.normalCdf((x - mu) / sigma);
    }

    @Override public double mean() { return mu; }
    @Override public double variance() { return sigma * sigma; }
    @Override public double sample(Random rng) { return mu + sigma * rng.nextGaussian(); }
    public double zScore(double x) { return (x - mu) / sigma; }
    public double mu() { return mu; }
    public double sigma() { return sigma; }
}
