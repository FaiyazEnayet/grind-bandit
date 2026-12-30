package com.grindbandit.research;

import com.grindbandit.calibration.CalibrationDiagnostics;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;
import java.util.List;

/**
 * Memory retention and spaced-repetition decay models matching
 * {@code grindbandit.research.retention}.
 *
 * <p>Supports exponential forgetting curves, power-law forgetting curves,
 * optimal review-interval inversion for a target recall probability, and
 * maximum-likelihood half-life estimation on binary delayed-quiz observations.
 */
public final class RetentionModel {

    public record RetentionObservation(
            double daysSincePractice,
            double initialStrength,
            boolean recalled) {

        public RetentionObservation {
            MathGuards.requireNonNegative(daysSincePractice, "daysSincePractice");
            MathGuards.requireProbability(initialStrength, "initialStrength");
        }
    }

    public record HalfLifeFit(
            double halfLifeDays,
            double logLoss,
            double brierScore,
            int observations,
            int iterations) {
    }

    public record RetentionEvaluation(
            double exponentialLogLoss,
            double exponentialBrier,
            double powerLawLogLoss,
            double powerLawBrier,
            double meanRecallRate,
            int observations) {
    }

    private RetentionModel() {
    }

    /**
     * Exponential retention decay {@code R(t) = s * 0.5^(t / h)}.
     */
    public static double exponentialRetention(
            double initialStrength, double daysElapsed, double halfLifeDays) {
        MathGuards.requireProbability(initialStrength, "initialStrength");
        MathGuards.requireNonNegative(daysElapsed, "daysElapsed");
        MathGuards.requirePositive(halfLifeDays, "halfLifeDays");
        return initialStrength * Math.pow(0.5, daysElapsed / halfLifeDays);
    }

    /**
     * Power-law retention decay {@code R(t) = s * (1 + t / scale)^(-exponent)}.
     */
    public static double powerLawRetention(
            double initialStrength, double daysElapsed, double scaleDays, double exponent) {
        MathGuards.requireProbability(initialStrength, "initialStrength");
        MathGuards.requireNonNegative(daysElapsed, "daysElapsed");
        MathGuards.requirePositive(scaleDays, "scaleDays");
        MathGuards.requirePositive(exponent, "exponent");
        return initialStrength * Math.pow(1.0 + daysElapsed / scaleDays, -exponent);
    }

    /**
     * Computes days until exponential recall probability drops to {@code targetRecall}.
     */
    public static double nextReviewIntervalDays(
            double initialStrength, double halfLifeDays, double targetRecall) {
        MathGuards.requireOpenInterval(initialStrength, 0.0, 1.0 + 1e-12, "initialStrength");
        MathGuards.requirePositive(halfLifeDays, "halfLifeDays");
        MathGuards.requireOpenInterval(targetRecall, 0.0, 1.0, "targetRecall");
        if (targetRecall >= initialStrength) {
            return 0.0;
        }
        return halfLifeDays * Math.log(initialStrength / targetRecall) / SpecialFunctions.LOG_2;
    }

    /**
     * Fits the exponential forgetting half-life on binary delayed-recall outcomes
     * via deterministic golden-section search in log-half-life space.
     */
    public static HalfLifeFit fitExponentialHalfLife(
            List<RetentionObservation> observations,
            double minHalfLifeDays,
            double maxHalfLifeDays,
            int maxIterations) {
        MathGuards.requireNonEmpty(observations, "observations");
        MathGuards.requirePositive(minHalfLifeDays, "minHalfLifeDays");
        if (maxHalfLifeDays <= minHalfLifeDays) {
            throw new IllegalArgumentException("maxHalfLifeDays must exceed minHalfLifeDays");
        }
        MathGuards.requirePositiveInt(maxIterations, "maxIterations");

        double lo = Math.log(minHalfLifeDays);
        double hi = Math.log(maxHalfLifeDays);
        double invPhi = (Math.sqrt(5.0) - 1.0) / 2.0;

        double c = hi - invPhi * (hi - lo);
        double d = lo + invPhi * (hi - lo);
        double fc = lossAtLogHalfLife(observations, c);
        double fd = lossAtLogHalfLife(observations, d);

        int iter = 0;
        for (; iter < maxIterations && (hi - lo) > 1e-7; iter++) {
            if (fc < fd) {
                hi = d;
                d = c;
                fd = fc;
                c = hi - invPhi * (hi - lo);
                fc = lossAtLogHalfLife(observations, c);
            } else {
                lo = c;
                c = d;
                fc = fd;
                d = lo + invPhi * (hi - lo);
                fd = lossAtLogHalfLife(observations, d);
            }
        }
        double bestLogH = 0.5 * (lo + hi);
        double bestH = Math.exp(bestLogH);

        double[] preds = new double[observations.size()];
        double[] outcomes = new double[observations.size()];
        for (int i = 0; i < observations.size(); i++) {
            RetentionObservation obs = observations.get(i);
            preds[i] = MathGuards.clamp(
                    exponentialRetention(obs.initialStrength(), obs.daysSincePractice(), bestH),
                    1e-12, 1.0 - 1e-12);
            outcomes[i] = obs.recalled() ? 1.0 : 0.0;
        }
        return new HalfLifeFit(
                bestH,
                CalibrationDiagnostics.computeLogLoss(preds, outcomes),
                CalibrationDiagnostics.computeBrierScore(preds, outcomes),
                observations.size(),
                iter);
    }

    private static double lossAtLogHalfLife(List<RetentionObservation> observations, double logH) {
        double h = Math.exp(logH);
        double total = 0.0;
        for (RetentionObservation obs : observations) {
            double p = exponentialRetention(obs.initialStrength(), obs.daysSincePractice(), h);
            double y = obs.recalled() ? 1.0 : 0.0;
            total += SpecialFunctions.binaryCrossEntropy(MathGuards.clamp(p, 0.0, 1.0), y, 1e-12);
        }
        return total / observations.size();
    }

    /**
     * Compares exponential and power-law retention models side by side on the
     * same delayed-quiz dataset.
     */
    public static RetentionEvaluation compareCurves(
            List<RetentionObservation> observations,
            double halfLifeDays,
            double powerScaleDays,
            double powerExponent) {
        MathGuards.requireNonEmpty(observations, "observations");
        int n = observations.size();
        double[] expP = new double[n];
        double[] powP = new double[n];
        double[] outcomes = new double[n];
        double recallSum = 0.0;

        for (int i = 0; i < n; i++) {
            RetentionObservation obs = observations.get(i);
            expP[i] = exponentialRetention(obs.initialStrength(), obs.daysSincePractice(), halfLifeDays);
            powP[i] = powerLawRetention(obs.initialStrength(), obs.daysSincePractice(),
                    powerScaleDays, powerExponent);
            double y = obs.recalled() ? 1.0 : 0.0;
            outcomes[i] = y;
            recallSum += y;
        }
        return new RetentionEvaluation(
                CalibrationDiagnostics.computeLogLoss(expP, outcomes),
                CalibrationDiagnostics.computeBrierScore(expP, outcomes),
                CalibrationDiagnostics.computeLogLoss(powP, outcomes),
                CalibrationDiagnostics.computeBrierScore(powP, outcomes),
                recallSum / n,
                n);
    }
}
