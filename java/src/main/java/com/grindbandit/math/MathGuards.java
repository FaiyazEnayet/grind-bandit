package com.grindbandit.math;

import java.util.Collection;
import java.util.List;
import java.util.Map;

/**
 * Strict numerical and structural validation helpers shared across the engine.
 *
 * <p>No silent coercion is performed: NaN, infinities, null references, empty
 * required collections, and out-of-range probabilities all fail immediately
 * with descriptive {@link IllegalArgumentException} messages.
 */
public final class MathGuards {

    public static final double PROBABILITY_TOLERANCE = 1e-9;
    public static final double RECORDED_PROPENSITY_TOLERANCE = 1e-6;
    public static final double CANDIDATE_SUM_TOLERANCE = 1e-6;
    public static final double CONSTANT_FEATURE_TOLERANCE = 1e-12;
    public static final double DEFAULT_LOG_LOSS_EPS = 1e-12;

    private MathGuards() {
    }

    public static double requireFinite(double value, String name) {
        if (!Double.isFinite(value)) {
            throw new IllegalArgumentException(name + " must be finite, got " + value);
        }
        return value;
    }

    public static double requirePositive(double value, String name) {
        requireFinite(value, name);
        if (value <= 0.0) {
            throw new IllegalArgumentException(name + " must be strictly positive, got " + value);
        }
        return value;
    }

    public static double requireNonNegative(double value, String name) {
        requireFinite(value, name);
        if (value < 0.0) {
            throw new IllegalArgumentException(name + " must be non-negative, got " + value);
        }
        return value;
    }

    public static double requireProbability(double value, String name) {
        requireFinite(value, name);
        if (value < 0.0 || value > 1.0) {
            throw new IllegalArgumentException(name + " must lie in [0, 1], got " + value);
        }
        return value;
    }

    public static double requireOpenUnitLeft(double value, String name) {
        requireFinite(value, name);
        if (value <= 0.0 || value > 1.0) {
            throw new IllegalArgumentException(name + " must lie in (0, 1], got " + value);
        }
        return value;
    }

    public static double requireOpenInterval(double value, double lo, double hi, String name) {
        requireFinite(value, name);
        if (value <= lo || value >= hi) {
            throw new IllegalArgumentException(
                    name + " must lie in (" + lo + ", " + hi + "), got " + value);
        }
        return value;
    }

    public static double requireClosedInterval(double value, double lo, double hi, String name) {
        requireFinite(value, name);
        if (value < lo || value > hi) {
            throw new IllegalArgumentException(
                    name + " must lie in [" + lo + ", " + hi + "], got " + value);
        }
        return value;
    }

    public static double requireBinaryOutcome(double value, String name) {
        requireFinite(value, name);
        if (value != 0.0 && value != 1.0) {
            throw new IllegalArgumentException(name + " must be 0 or 1, got " + value);
        }
        return value;
    }

    public static int requirePositiveInt(int value, String name) {
        if (value <= 0) {
            throw new IllegalArgumentException(name + " must be a positive integer, got " + value);
        }
        return value;
    }

    public static int requireAtLeast(int value, int min, String name) {
        if (value < min) {
            throw new IllegalArgumentException(name + " must be at least " + min + ", got " + value);
        }
        return value;
    }

    public static String requireNonBlank(String value, String name) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(name + " must be non-blank");
        }
        return value;
    }

    public static <T> T requireNonNull(T value, String name) {
        if (value == null) {
            throw new IllegalArgumentException(name + " must not be null");
        }
        return value;
    }

    public static <T> Collection<T> requireNonEmpty(Collection<T> values, String name) {
        if (values == null || values.isEmpty()) {
            throw new IllegalArgumentException(name + " must be non-empty");
        }
        return values;
    }

    public static double[] requireNonEmpty(double[] values, String name) {
        if (values == null || values.length == 0) {
            throw new IllegalArgumentException(name + " must be non-empty");
        }
        return values;
    }

    public static double[] requireFiniteVector(double[] values, String name) {
        requireNonEmpty(values, name);
        for (int i = 0; i < values.length; i++) {
            requireFinite(values[i], name + "[" + i + "]");
        }
        return values;
    }

    public static double[] requireProbabilities(double[] probs, String name) {
        requireNonEmpty(probs, name);
        for (int i = 0; i < probs.length; i++) {
            requireProbability(probs[i], name + "[" + i + "]");
        }
        return probs;
    }

    public static double[] requireBinaryOutcomes(double[] outcomes, int expectedLength, String name) {
        if (outcomes == null || outcomes.length != expectedLength) {
            int actual = outcomes == null ? -1 : outcomes.length;
            throw new IllegalArgumentException(
                    name + " length (" + actual + ") must match expected length (" + expectedLength + ")");
        }
        for (int i = 0; i < outcomes.length; i++) {
            requireBinaryOutcome(outcomes[i], name + "[" + i + "]");
        }
        return outcomes;
    }

    public static double[] requireSameLength(double[] a, double[] b, String nameA, String nameB) {
        requireNonNull(a, nameA);
        requireNonNull(b, nameB);
        if (a.length != b.length) {
            throw new IllegalArgumentException(
                    nameA + " length (" + a.length + ") must equal " + nameB + " length (" + b.length + ")");
        }
        return a;
    }

    public static void requireMatchingDimension(double[] v, int expectedDim, String name) {
        requireNonNull(v, name);
        if (v.length != expectedDim) {
            throw new IllegalArgumentException(
                    name + " dimension (" + v.length + ") must equal expected (" + expectedDim + ")");
        }
    }

    public static double clamp(double value, double lo, double hi) {
        if (lo > hi) {
            throw new IllegalArgumentException("clamp lower bound " + lo + " exceeds upper bound " + hi);
        }
        if (value < lo) {
            return lo;
        }
        return Math.min(value, hi);
    }

    public static boolean approxEqual(double a, double b, double tolerance) {
        return Double.isFinite(a) && Double.isFinite(b) && Math.abs(a - b) <= tolerance;
    }

    public static double validateProbabilityDistribution(
            Map<String, Double> dist, double sumTolerance, String name) {
        if (dist == null || dist.isEmpty()) {
            throw new IllegalArgumentException(name + " must not be empty");
        }
        double total = 0.0;
        boolean hasPositive = false;
        for (Map.Entry<String, Double> entry : dist.entrySet()) {
            String action = entry.getKey();
            Double p = entry.getValue();
            if (action == null || action.isEmpty()) {
                throw new IllegalArgumentException(name + " contains null or empty action key");
            }
            if (p == null) {
                throw new IllegalArgumentException(name + " probability for '" + action + "' is null");
            }
            requireProbability(p, name + "['" + action + "']");
            total += p;
            if (p > 0.0) {
                hasPositive = true;
            }
        }
        if (Math.abs(total - 1.0) > sumTolerance) {
            throw new IllegalArgumentException(name + " probabilities must sum to 1, got " + total);
        }
        if (!hasPositive) {
            throw new IllegalArgumentException(name + " puts zero probability on every action");
        }
        return total;
    }

    public static double[] toDoubleArray(List<Double> values, String name) {
        requireNonNull(values, name);
        double[] out = new double[values.size()];
        for (int i = 0; i < values.size(); i++) {
            Double v = values.get(i);
            if (v == null) {
                throw new IllegalArgumentException(name + "[" + i + "] is null");
            }
            out[i] = requireFinite(v, name + "[" + i + "]");
        }
        return out;
    }
}
