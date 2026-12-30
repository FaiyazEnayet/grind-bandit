package com.grindbandit.simulation;

import com.grindbandit.math.MathGuards;

/**
 * Memory retention and forgetting curve models: Ebbinghaus exponential decay,
 * power-law decay, Half-Life Regression (HLR), and SM-2 interval scheduling.
 */
public final class ForgettingCurveSimulator {

    public record Sm2State(int repetitions, double easinessFactor, int intervalDays) {
        public Sm2State {
            if (repetitions < 0 || intervalDays < 0) {
                throw new IllegalArgumentException("repetitions and intervalDays must be >= 0");
            }
            MathGuards.requirePositive(easinessFactor, "easinessFactor");
        }
    }

    private ForgettingCurveSimulator() {
    }

    public static double exponentialRetention(double elapsedDays, double stabilityDays) {
        MathGuards.requireNonNegative(elapsedDays, "elapsedDays");
        MathGuards.requirePositive(stabilityDays, "stabilityDays");
        return Math.exp(-elapsedDays / stabilityDays);
    }

    public static double powerLawRetention(double elapsedDays, double stabilityDays, double decayExponent) {
        MathGuards.requireNonNegative(elapsedDays, "elapsedDays");
        MathGuards.requirePositive(stabilityDays, "stabilityDays");
        MathGuards.requirePositive(decayExponent, "decayExponent");
        return Math.pow(1.0 + elapsedDays / stabilityDays, -decayExponent);
    }

    /**
     * Half-Life Regression recall probability: p = 2^(-delta / halfLife).
     */
    public static double halfLifeRetention(double elapsedDays, double halfLifeDays) {
        MathGuards.requireNonNegative(elapsedDays, "elapsedDays");
        MathGuards.requirePositive(halfLifeDays, "halfLifeDays");
        return Math.pow(2.0, -elapsedDays / halfLifeDays);
    }

    /**
     * SuperMemo-2 (SM-2) review scheduler update given recall quality in [0, 5].
     */
    public static Sm2State updateSm2(Sm2State prev, int quality) {
        MathGuards.requireNonNull(prev, "prev");
        if (quality < 0 || quality > 5) {
            throw new IllegalArgumentException("SM-2 quality must be in [0, 5]");
        }
        double ef = prev.easinessFactor() + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02));
        ef = Math.max(1.3, ef);
        if (quality < 3) {
            return new Sm2State(0, ef, 1);
        }
        int nextReps = prev.repetitions() + 1;
        int nextInterval = switch (nextReps) {
            case 1 -> 1;
            case 2 -> 6;
            default -> Math.max(1, (int) Math.round(prev.intervalDays() * ef));
        };
        return new Sm2State(nextReps, ef, nextInterval);
    }
}
