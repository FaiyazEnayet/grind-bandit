package com.grindbandit.stats;

import com.grindbandit.math.MathGuards;
import java.util.Arrays;

/**
 * Multiple-hypothesis testing corrections for policy sweeps and guardrail suites.
 */
public final class MultipleTesting {

    public enum Method {
        BONFERRONI,
        HOLM,
        HOCHBERG,
        BENJAMINI_HOCHBERG,
        BENJAMINI_YEKUTIELI
    }

    public record AdjustmentResult(
            Method method,
            double alpha,
            double[] rawPValues,
            double[] adjustedPValues,
            boolean[] rejected,
            int rejectedCount) {
    }

    private MultipleTesting() {
    }

    public static AdjustmentResult adjust(double[] pValues, double alpha, Method method) {
        MathGuards.requireNonEmpty(pValues, "pValues");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        MathGuards.requireNonNull(method, "method");
        double[] clean = MathGuards.requireProbabilities(pValues, "pValues");
        double[] adjusted = switch (method) {
            case BONFERRONI -> bonferroni(clean);
            case HOLM -> holm(clean);
            case HOCHBERG -> hochberg(clean);
            case BENJAMINI_HOCHBERG -> benjaminiHochberg(clean);
            case BENJAMINI_YEKUTIELI -> benjaminiYekutieli(clean);
        };
        boolean[] rejected = new boolean[clean.length];
        int count = 0;
        for (int i = 0; i < adjusted.length; i++) {
            rejected[i] = adjusted[i] <= alpha;
            if (rejected[i]) {
                count++;
            }
        }
        return new AdjustmentResult(method, alpha, clean.clone(), adjusted, rejected, count);
    }

    public static double[] bonferroni(double[] pValues) {
        MathGuards.requireProbabilities(pValues, "pValues");
        int m = pValues.length;
        double[] out = new double[m];
        for (int i = 0; i < m; i++) {
            out[i] = Math.min(1.0, pValues[i] * m);
        }
        return out;
    }

    public static double[] holm(double[] pValues) {
        MathGuards.requireProbabilities(pValues, "pValues");
        int m = pValues.length;
        Integer[] order = sortedIndices(pValues);
        double[] out = new double[m];
        double runningMax = 0.0;
        for (int k = 0; k < m; k++) {
            int idx = order[k];
            double val = Math.min(1.0, pValues[idx] * (m - k));
            runningMax = Math.max(runningMax, val);
            out[idx] = runningMax;
        }
        return out;
    }

    public static double[] hochberg(double[] pValues) {
        MathGuards.requireProbabilities(pValues, "pValues");
        int m = pValues.length;
        Integer[] order = sortedIndices(pValues);
        double[] out = new double[m];
        double runningMin = 1.0;
        for (int k = m - 1; k >= 0; k--) {
            int idx = order[k];
            double val = Math.min(1.0, pValues[idx] * (m - k));
            runningMin = Math.min(runningMin, val);
            out[idx] = runningMin;
        }
        return out;
    }

    public static double[] benjaminiHochberg(double[] pValues) {
        return fdrStepUp(pValues, 1.0);
    }

    public static double[] benjaminiYekutieli(double[] pValues) {
        MathGuards.requireProbabilities(pValues, "pValues");
        double harmonic = 0.0;
        for (int i = 1; i <= pValues.length; i++) {
            harmonic += 1.0 / i;
        }
        return fdrStepUp(pValues, harmonic);
    }

    private static double[] fdrStepUp(double[] pValues, double cFactor) {
        MathGuards.requireProbabilities(pValues, "pValues");
        int m = pValues.length;
        Integer[] order = sortedIndices(pValues);
        double[] out = new double[m];
        double runningMin = 1.0;
        for (int k = m - 1; k >= 0; k--) {
            int idx = order[k];
            double rank = k + 1.0;
            double val = Math.min(1.0, (pValues[idx] * m * cFactor) / rank);
            runningMin = Math.min(runningMin, val);
            out[idx] = runningMin;
        }
        return out;
    }

    private static Integer[] sortedIndices(double[] values) {
        Integer[] order = new Integer[values.length];
        for (int i = 0; i < values.length; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (i, j) -> Double.compare(values[i], values[j]));
        return order;
    }
}
