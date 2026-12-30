package com.grindbandit.experiment.ab;

import com.grindbandit.math.special.SpecialFunctions;

/**
 * Sample size and statistical power calculations for two-proportion and
 * two-mean randomized experiments using normal approximations.
 */
public final class PowerCalculator {

    private PowerCalculator() {}

    public static int sampleSizeForProportions(double p1, double p2, double alpha, double power) {
        double delta = Math.abs(p2 - p1);
        if (delta <= 1e-9) {
            throw new IllegalArgumentException("Effect size must be strictly positive");
        }
        double zAlpha = inverseNormalCdf(1.0 - alpha / 2.0);
        double zBeta = inverseNormalCdf(power);
        double pBar = 0.5 * (p1 + p2);
        double term1 = zAlpha * Math.sqrt(2.0 * pBar * (1.0 - pBar));
        double term2 = zBeta * Math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2));
        double n = Math.pow((term1 + term2) / delta, 2.0);
        return (int) Math.ceil(n);
    }

    public static int sampleSizeForMeans(double delta, double stdDev, double alpha, double power) {
        if (Math.abs(delta) <= 1e-9 || stdDev <= 0.0) {
            throw new IllegalArgumentException("delta must be non-zero and stdDev positive");
        }
        double zAlpha = inverseNormalCdf(1.0 - alpha / 2.0);
        double zBeta = inverseNormalCdf(power);
        double n = 2.0 * Math.pow(((zAlpha + zBeta) * stdDev) / delta, 2.0);
        return (int) Math.ceil(n);
    }

    public static double powerForProportions(double p1, double p2, int nPerArm, double alpha) {
        double delta = Math.abs(p2 - p1);
        double zAlpha = inverseNormalCdf(1.0 - alpha / 2.0);
        double pBar = 0.5 * (p1 + p2);
        double se0 = Math.sqrt(2.0 * pBar * (1.0 - pBar) / Math.max(1, nPerArm));
        double se1 = Math.sqrt((p1 * (1.0 - p1) + p2 * (1.0 - p2)) / Math.max(1, nPerArm));
        if (se1 <= 1e-15) return delta > 0.0 ? 1.0 : alpha;
        double z = (delta - zAlpha * se0) / se1;
        return 0.5 * (1.0 + SpecialFunctions.erf(z / Math.sqrt(2.0)));
    }

    public static double minimumDetectableEffect(double baselineRate, int nPerArm, double alpha, double power) {
        double lo = 1e-5;
        double hi = Math.min(0.99 - baselineRate, 0.99);
        if (hi <= lo) hi = baselineRate - 0.01;
        for (int i = 0; i < 60; i++) {
            double mid = 0.5 * (lo + hi);
            double p = powerForProportions(baselineRate, baselineRate + mid, nPerArm, alpha);
            if (p < power) lo = mid;
            else hi = mid;
        }
        return 0.5 * (lo + hi);
    }

    /**
     * Acklam-style rational approximation for the standard normal quantile function.
     */
    public static double inverseNormalCdf(double p) {
        double cp = Math.max(1e-12, Math.min(1.0 - 1e-12, p));
        double lo = -8.0;
        double hi = 8.0;
        for (int i = 0; i < 70; i++) {
            double mid = 0.5 * (lo + hi);
            double cdf = 0.5 * (1.0 + SpecialFunctions.erf(mid / Math.sqrt(2.0)));
            if (cdf < cp) lo = mid;
            else hi = mid;
        }
        return 0.5 * (lo + hi);
    }
}
