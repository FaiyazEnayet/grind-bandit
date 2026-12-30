package com.grindbandit.scheduling;

/**
 * Simple power-law memory stability model inspired by FSRS for predicting
 * retrievability and computing target-retention review intervals.
 */
public final class FsrsParameters {

    private static final double DECAY_FACTOR = 19.0 / 81.0;
    private static final double POWER = -0.5;

    private final double initialStabilityAgain;
    private final double initialStabilityGood;
    private final double initialStabilityEasy;
    private final double stabilityGrowthFactor;

    public FsrsParameters(
            double initialStabilityAgain,
            double initialStabilityGood,
            double initialStabilityEasy,
            double stabilityGrowthFactor) {
        this.initialStabilityAgain = initialStabilityAgain;
        this.initialStabilityGood = initialStabilityGood;
        this.initialStabilityEasy = initialStabilityEasy;
        this.stabilityGrowthFactor = stabilityGrowthFactor;
    }

    public static FsrsParameters defaults() {
        return new FsrsParameters(0.4, 2.4, 5.8, 1.8);
    }

    public double retrievability(double elapsedDays, double stabilityDays) {
        if (elapsedDays <= 0.0) {
            return 1.0;
        }
        double s = Math.max(0.1, stabilityDays);
        return Math.pow(1.0 + DECAY_FACTOR * (elapsedDays / s), POWER);
    }

    public double nextIntervalDays(double stabilityDays, double targetRetention) {
        double r = Math.max(0.5, Math.min(0.99, targetRetention));
        double factor = (Math.pow(r, 1.0 / POWER) - 1.0) / DECAY_FACTOR;
        return Math.max(1.0, stabilityDays * factor);
    }

    public double updateStability(double currentStability, int grade, double retrievabilityNow) {
        if (currentStability <= 0.0) {
            return switch (grade) {
                case 1 -> initialStabilityAgain;
                case 4 -> initialStabilityEasy;
                default -> initialStabilityGood;
            };
        }
        if (grade <= 1) {
            return Math.max(0.4, currentStability * 0.35);
        }
        double bonus = grade == 4 ? 1.3 : (grade == 2 ? 0.85 : 1.0);
        double gain = 1.0 + (stabilityGrowthFactor - 1.0) * (1.0 - retrievabilityNow + 0.2) * bonus;
        return Math.min(3650.0, currentStability * gain);
    }
}
