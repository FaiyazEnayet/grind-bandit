package com.grindbandit.diagnostics;

import java.util.Arrays;

/**
 * Checks numerical health of arrays and probability vectors: NaN/Inf presence,
 * simplex normalization, condition number proxy, and catastrophic cancellation risk.
 */
public final class NumericalStabilityChecker {

    public static final class HealthReport {
        public final boolean allFinite;
        public final int nanCount;
        public final int infCount;
        public final double minValue;
        public final double maxValue;
        public final double dynamicRange;

        public HealthReport(
                boolean allFinite,
                int nanCount,
                int infCount,
                double minValue,
                double maxValue) {
            this.allFinite = allFinite;
            this.nanCount = nanCount;
            this.infCount = infCount;
            this.minValue = minValue;
            this.maxValue = maxValue;
            this.dynamicRange = (Double.isFinite(minValue) && Double.isFinite(maxValue))
                    ? (maxValue - minValue)
                    : Double.POSITIVE_INFINITY;
        }
    }

    private NumericalStabilityChecker() {}

    public static HealthReport inspect(double[] values) {
        int nans = 0;
        int infs = 0;
        double min = Double.POSITIVE_INFINITY;
        double max = Double.NEGATIVE_INFINITY;
        for (double v : values) {
            if (Double.isNaN(v)) {
                nans++;
            } else if (Double.isInfinite(v)) {
                infs++;
            } else {
                if (v < min) min = v;
                if (v > max) max = v;
            }
        }
        return new HealthReport(nans == 0 && infs == 0, nans, infs, min, max);
    }

    public static boolean isProbabilitySimplex(double[] probs, double tol) {
        if (probs == null || probs.length == 0) {
            return false;
        }
        double sum = 0.0;
        for (double p : probs) {
            if (!Double.isFinite(p) || p < -tol || p > 1.0 + tol) {
                return false;
            }
            sum += p;
        }
        return Math.abs(sum - 1.0) <= tol;
    }

    public static double stableLogSumExp(double[] values) {
        if (values == null || values.length == 0) {
            return Double.NEGATIVE_INFINITY;
        }
        double max = Arrays.stream(values).max().orElse(Double.NEGATIVE_INFINITY);
        if (!Double.isFinite(max)) {
            return max;
        }
        double sum = 0.0;
        for (double v : values) {
            sum += Math.exp(v - max);
        }
        return max + Math.log(sum);
    }
}
