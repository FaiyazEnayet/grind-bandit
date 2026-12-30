package com.grindbandit.simulation;

import java.util.Random;

/**
 * Reward noise generators covering Gaussian, Student-t heavy-tailed,
 * contaminated mixture, and heteroscedastic Bernoulli models.
 */
public final class RewardNoiseModels {

    private RewardNoiseModels() {}

    public static double gaussian(double mean, double stdDev, Random rng) {
        return mean + stdDev * rng.nextGaussian();
    }

    public static double heavyTailed(double mean, double scale, int df, Random rng) {
        double z = rng.nextGaussian();
        double chi2 = 0.0;
        for (int i = 0; i < Math.max(1, df); i++) {
            double g = rng.nextGaussian();
            chi2 += g * g;
        }
        return mean + scale * z / Math.sqrt(chi2 / Math.max(1, df));
    }

    public static double contaminated(
            double mean, double stdDev, double outlierProb, double outlierScale, Random rng) {
        if (rng.nextDouble() < outlierProb) {
            return mean + outlierScale * stdDev * rng.nextGaussian();
        }
        return mean + stdDev * rng.nextGaussian();
    }

    public static double bernoulli(double probability, Random rng) {
        double p = Math.max(0.0, Math.min(1.0, probability));
        return rng.nextDouble() < p ? 1.0 : 0.0;
    }

    public static double heteroscedastic(double mean, double baseStd, double contextNorm, Random rng) {
        double std = baseStd * (1.0 + 0.5 * Math.abs(contextNorm));
        return mean + std * rng.nextGaussian();
    }
}
