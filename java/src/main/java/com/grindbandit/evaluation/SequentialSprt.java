package com.grindbandit.evaluation;

import com.grindbandit.math.MathGuards;

/**
 * Wald's Sequential Probability Ratio Test (SPRT) for Bernoulli reward streams
 * supporting early stopping with controlled Type I (alpha) and Type II (beta) error.
 */
public final class SequentialSprt {

    public enum Decision {
        CONTINUE,
        ACCEPT_H0,
        ACCEPT_H1
    }

    private final double p0;
    private final double p1;
    private final double lowerBound;
    private final double upperBound;
    private double logLikelihoodRatio;
    private int observations;
    private int successes;

    public SequentialSprt(double p0, double p1, double alpha, double beta) {
        this.p0 = MathGuards.requireOpenInterval(p0, 0.0, 1.0, "p0");
        this.p1 = MathGuards.requireOpenInterval(p1, 0.0, 1.0, "p1");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        MathGuards.requireOpenInterval(beta, 0.0, 1.0, "beta");
        if (Math.abs(p1 - p0) < 1e-12) {
            throw new IllegalArgumentException("p0 and p1 must differ");
        }
        this.lowerBound = Math.log(beta / (1.0 - alpha));
        this.upperBound = Math.log((1.0 - beta) / alpha);
    }

    public Decision update(boolean success) {
        observations++;
        if (success) {
            successes++;
            logLikelihoodRatio += Math.log(p1 / p0);
        } else {
            logLikelihoodRatio += Math.log((1.0 - p1) / (1.0 - p0));
        }
        return decision();
    }

    public Decision decision() {
        if (logLikelihoodRatio >= upperBound) {
            return Decision.ACCEPT_H1;
        }
        if (logLikelihoodRatio <= lowerBound) {
            return Decision.ACCEPT_H0;
        }
        return Decision.CONTINUE;
    }

    public double logLikelihoodRatio() {
        return logLikelihoodRatio;
    }

    public double lowerBound() {
        return lowerBound;
    }

    public double upperBound() {
        return upperBound;
    }

    public int observations() {
        return observations;
    }

    public int successes() {
        return successes;
    }
}
