package com.grindbandit.portfolio;

/**
 * Kelly Criterion optimal allocation fraction calculators for Bernoulli and
 * continuous Gaussian reward streams (with fractional Kelly damping).
 */
public final class KellyCriterion {

    private KellyCriterion() {}

    public static double binaryKellyFraction(double winProbability, double payoutOdds) {
        if (payoutOdds <= 0.0) {
            throw new IllegalArgumentException("payoutOdds must be positive");
        }
        double q = 1.0 - winProbability;
        double f = (payoutOdds * winProbability - q) / payoutOdds;
        return Math.max(0.0, f);
    }

    public static double fractionalBinaryKelly(double winProbability, double payoutOdds, double fraction) {
        double scale = Math.max(0.0, Math.min(1.0, fraction));
        return scale * binaryKellyFraction(winProbability, payoutOdds);
    }

    public static double gaussianKelly(double excessMeanReturn, double variance) {
        if (variance <= 1e-12) {
            return 0.0;
        }
        return excessMeanReturn / variance;
    }
}
