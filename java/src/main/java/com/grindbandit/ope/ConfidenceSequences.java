package com.grindbandit.ope;

import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.List;

/**
 * Anytime-valid sequential confidence sequences for continuous monitoring of
 * bounded bandit rewards or doubly robust pseudo-outcomes.
 *
 * <p>Implements a stitched Hoeffding mixture bound and an empirical Bernstein
 * confidence sequence so peeking at intermediate sample sizes does not
 * inflate false-adoption error rates.
 */
public final class ConfidenceSequences {

    public record IntervalPoint(
            int step,
            double runningMean,
            double lowerBound,
            double upperBound,
            double halfWidth) {
    }

    private ConfidenceSequences() {
    }

    /**
     * Anytime-valid Hoeffding confidence sequence for observations bounded in
     * {@code [lowerRange, upperRange]}.
     */
    public static List<IntervalPoint> hoeffdingSequence(
            double[] observations,
            double lowerRange,
            double upperRange,
            double alpha) {
        MathGuards.requireNonEmpty(observations, "observations");
        if (lowerRange >= upperRange) {
            throw new IllegalArgumentException("lowerRange must be strictly less than upperRange");
        }
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");

        double widthScale = upperRange - lowerRange;
        double sum = 0.0;
        List<IntervalPoint> out = new ArrayList<>(observations.length);
        for (int i = 0; i < observations.length; i++) {
            int t = i + 1;
            sum += observations[i];
            double mean = sum / t;
            // Union bound via pi^2/6 sum_t 1/t^2 spending schedule.
            double deltaT = alpha * 6.0 / (Math.PI * Math.PI * t * t);
            double radius = widthScale * Math.sqrt(Math.log(2.0 / deltaT) / (2.0 * t));
            out.add(new IntervalPoint(
                    t, mean,
                    Math.max(lowerRange, mean - radius),
                    Math.min(upperRange, mean + radius),
                    radius));
        }
        return out;
    }

    /**
     * Anytime-valid empirical Bernstein confidence sequence adapting to observed
     * variance while preserving bounded-range validity.
     */
    public static List<IntervalPoint> empiricalBernsteinSequence(
            double[] observations,
            double lowerRange,
            double upperRange,
            double alpha) {
        MathGuards.requireNonEmpty(observations, "observations");
        if (lowerRange >= upperRange) {
            throw new IllegalArgumentException("lowerRange must be strictly less than upperRange");
        }
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");

        double range = upperRange - lowerRange;
        double mean = 0.0;
        double m2 = 0.0;
        List<IntervalPoint> out = new ArrayList<>(observations.length);

        for (int i = 0; i < observations.length; i++) {
            int t = i + 1;
            double x = observations[i];
            double delta = x - mean;
            mean += delta / t;
            m2 += delta * (x - mean);
            double sampleVar = t > 1 ? m2 / (t - 1) : (range * range / 4.0);
            double deltaT = alpha * 6.0 / (Math.PI * Math.PI * t * t);
            double logTerm = Math.log(3.0 / deltaT);
            double radius = Math.sqrt(2.0 * sampleVar * logTerm / t)
                    + (3.0 * range * logTerm) / t;
            out.add(new IntervalPoint(
                    t, mean,
                    Math.max(lowerRange, mean - radius),
                    Math.min(upperRange, mean + radius),
                    radius));
        }
        return out;
    }
}
