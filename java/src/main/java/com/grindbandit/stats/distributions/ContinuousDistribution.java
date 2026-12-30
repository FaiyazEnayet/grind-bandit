package com.grindbandit.stats.distributions;

import java.util.Random;

/**
 * Common interface for univariate continuous probability distributions.
 */
public interface ContinuousDistribution {
    double pdf(double x);
    double logPdf(double x);
    double cdf(double x);
    double mean();
    double variance();
    double sample(Random rng);

    default double stdDev() {
        return Math.sqrt(Math.max(0.0, variance()));
    }
}
