package com.grindbandit.experiment.ab;

/**
 * Wald's Sequential Probability Ratio Test (SPRT) for Bernoulli conversion rates
 * with configurable Type-I (alpha) and Type-II (beta) error boundaries.
 */
public final class SequentialSprt {

    public enum Decision {
        CONTINUE,
        REJECT_NULL,
        ACCEPT_NULL
    }

    private final double p0;
    private final double p1;
    private final double lowerBound;
    private final double upperBound;
    private double logLikelihoodRatio;
    private long observations;

    public SequentialSprt(double p0, double p1, double alpha, double beta) {
        this.p0 = Math.max(1e-6, Math.min(1.0 - 1e-6, p0));
        this.p1 = Math.max(1e-6, Math.min(1.0 - 1e-6, p1));
        this.upperBound = Math.log((1.0 - beta) / alpha);
        this.lowerBound = Math.log(beta / (1.0 - alpha));
    }

    public Decision observe(boolean success) {
        observations++;
        if (success) {
            logLikelihoodRatio += Math.log(p1 / p0);
        } else {
            logLikelihoodRatio += Math.log((1.0 - p1) / (1.0 - p0));
        }
        if (logLikelihoodRatio >= upperBound) return Decision.REJECT_NULL;
        if (logLikelihoodRatio <= lowerBound) return Decision.ACCEPT_NULL;
        return Decision.CONTINUE;
    }

    public double logLikelihoodRatio() { return logLikelihoodRatio; }
    public double lowerBound() { return lowerBound; }
    public double upperBound() { return upperBound; }
    public long observations() { return observations; }
}
