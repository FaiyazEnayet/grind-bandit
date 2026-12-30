package com.grindbandit.stats.distributions;

import com.grindbandit.math.special.SpecialFunctions;
import java.util.Random;

/** Log-Normal distribution for skewed latency and session-duration modeling. */
public final class LogNormalDist implements ContinuousDistribution {
    private final double mu;
    private final double sigma;

    public LogNormalDist(double mu, double sigma) {
        if (sigma <= 0.0) throw new IllegalArgumentException("sigma must be positive");
        this.mu = mu;
        this.sigma = sigma;
    }

    @Override public double pdf(double x) {
        if (x <= 0.0) return 0.0;
        double z = (Math.log(x) - mu) / sigma;
        return Math.exp(-0.5 * z * z) / (x * sigma * Math.sqrt(2.0 * Math.PI));
    }

    @Override public double logPdf(double x) {
        if (x <= 0.0) return Double.NEGATIVE_INFINITY;
        double z = (Math.log(x) - mu) / sigma;
        return -Math.log(x) - Math.log(sigma) - 0.5 * Math.log(2.0 * Math.PI) - 0.5 * z * z;
    }

    @Override public double cdf(double x) {
        if (x <= 0.0) return 0.0;
        return SpecialFunctions.normalCdf((Math.log(x) - mu) / sigma);
    }

    @Override public double mean() { return Math.exp(mu + 0.5 * sigma * sigma); }
    @Override public double variance() {
        double s2 = sigma * sigma;
        return (Math.exp(s2) - 1.0) * Math.exp(2.0 * mu + s2);
    }
    @Override public double sample(Random rng) { return Math.exp(mu + sigma * rng.nextGaussian()); }
    public double median() { return Math.exp(mu); }
}
