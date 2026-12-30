package com.grindbandit.privacy;

import java.util.Random;

/**
 * Differential privacy noise mechanisms: Laplace and Gaussian calibration
 * for bounded-sensitivity queries in privacy-preserving bandit logging.
 */
public final class DifferentialPrivacyNoise {

    private DifferentialPrivacyNoise() {}

    public static double laplaceNoise(double sensitivity, double epsilon, Random rng) {
        if (epsilon <= 0.0) {
            throw new IllegalArgumentException("epsilon must be positive");
        }
        double scale = sensitivity / epsilon;
        double u = rng.nextDouble() - 0.5;
        return -scale * Math.signum(u) * Math.log(1.0 - 2.0 * Math.abs(u));
    }

    public static double gaussianNoise(double l2Sensitivity, double epsilon, double delta, Random rng) {
        if (epsilon <= 0.0 || delta <= 0.0 || delta >= 1.0) {
            throw new IllegalArgumentException("Invalid epsilon/delta parameters");
        }
        double sigma = l2Sensitivity * Math.sqrt(2.0 * Math.log(1.25 / delta)) / epsilon;
        return sigma * rng.nextGaussian();
    }

    public static double privatizeBoundedMean(
            double[] values, double lower, double upper, double epsilon, Random rng) {
        int n = values.length;
        if (n == 0) return 0.0;
        double sum = 0.0;
        for (double v : values) {
            sum += Math.max(lower, Math.min(upper, v));
        }
        double sens = (upper - lower) / n;
        return (sum / n) + laplaceNoise(sens, epsilon, rng);
    }
}
