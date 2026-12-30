package com.grindbandit.math;

import java.util.Arrays;

/**
 * Exact descriptive statistics utilities matching {@code ope_diagnostics.py}
 * and {@code ope_estimators.py} conventions (sample variance with ddof=1,
 * linear-interpolation percentiles, null/absent SE for single observations).
 */
public final class DescriptiveStats {

    private DescriptiveStats() {
    }

    public static record MeanAndSe(double mean, Double standardError, int count) {
        public boolean hasStandardError() {
            return standardError != null;
        }
    }

    public static double mean(double[] values) {
        MathGuards.requireNonEmpty(values, "values");
        return VectorOps.sum(values) / values.length;
    }

    /**
     * Sample variance with Bessel's correction ({@code ddof = 1}).
     * Returns {@code null} when fewer than two observations are supplied.
     */
    public static Double sampleVariance(double[] values) {
        MathGuards.requireNonEmpty(values, "values");
        if (values.length < 2) {
            return null;
        }
        double m = mean(values);
        double ss = 0.0;
        for (double v : values) {
            double d = v - m;
            ss += d * d;
        }
        return ss / (values.length - 1);
    }

    public static Double sampleStdDev(double[] values) {
        Double var = sampleVariance(values);
        return var == null ? null : Math.sqrt(var);
    }

    public static double populationVariance(double[] values) {
        MathGuards.requireNonEmpty(values, "values");
        double m = mean(values);
        double ss = 0.0;
        for (double v : values) {
            double d = v - m;
            ss += d * d;
        }
        return ss / values.length;
    }

    public static double populationStdDev(double[] values) {
        return Math.sqrt(populationVariance(values));
    }

    /**
     * Mean and sample standard error of a list of terms. Matches Python's
     * {@code _mean_and_se}: a single observation has {@code standardError = null},
     * never {@code 0.0}.
     */
    public static MeanAndSe meanAndSe(double[] terms) {
        MathGuards.requireNonEmpty(terms, "terms");
        int n = terms.length;
        double m = VectorOps.sum(terms) / n;
        if (n == 1) {
            return new MeanAndSe(m, null, 1);
        }
        double ss = 0.0;
        for (double t : terms) {
            double d = t - m;
            ss += d * d;
        }
        double var = ss / (n - 1);
        return new MeanAndSe(m, Math.sqrt(var / n), n);
    }

    /**
     * Linear-interpolation percentile matching {@code ope_diagnostics._percentile}
     * and {@code numpy.percentile(..., method="linear")}.
     *
     * @param sortedValues array sorted in non-decreasing order
     * @param pct percentile in {@code [0, 100]}
     */
    public static double percentileSorted(double[] sortedValues, double pct) {
        MathGuards.requireClosedInterval(pct, 0.0, 100.0, "pct");
        if (sortedValues == null || sortedValues.length == 0) {
            return 0.0;
        }
        if (sortedValues.length == 1) {
            return sortedValues[0];
        }
        double rank = (pct / 100.0) * (sortedValues.length - 1);
        int low = (int) Math.floor(rank);
        int high = (int) Math.ceil(rank);
        if (low == high) {
            return sortedValues[low];
        }
        double frac = rank - low;
        return sortedValues[low] * (1.0 - frac) + sortedValues[high] * frac;
    }

    public static double percentile(double[] values, double pct) {
        if (values == null || values.length == 0) {
            return 0.0;
        }
        double[] copy = Arrays.copyOf(values, values.length);
        Arrays.sort(copy);
        return percentileSorted(copy, pct);
    }

    public static double median(double[] values) {
        return percentile(values, 50.0);
    }

    public static double iqr(double[] values) {
        double[] copy = Arrays.copyOf(values, values.length);
        Arrays.sort(copy);
        return percentileSorted(copy, 75.0) - percentileSorted(copy, 25.0);
    }

    /**
     * Kish effective sample size {@code (sum w)^2 / sum w^2}, returning 0 when
     * {@code sum w^2 == 0}.
     */
    public static double kishEss(double[] weights) {
        MathGuards.requireNonEmpty(weights, "weights");
        double sumW = 0.0;
        double sumW2 = 0.0;
        for (double w : weights) {
            MathGuards.requireNonNegative(w, "weight");
            sumW += w;
            sumW2 += w * w;
        }
        return sumW2 > 0.0 ? (sumW * sumW) / sumW2 : 0.0;
    }

    public static double covariance(double[] x, double[] y) {
        MathGuards.requireSameLength(x, y, "x", "y");
        if (x.length < 2) {
            throw new IllegalArgumentException("At least 2 observations required for covariance");
        }
        double mx = mean(x);
        double my = mean(y);
        double sum = 0.0;
        for (int i = 0; i < x.length; i++) {
            sum += (x[i] - mx) * (y[i] - my);
        }
        return sum / (x.length - 1);
    }

    public static double pearsonCorrelation(double[] x, double[] y) {
        double cov = covariance(x, y);
        Double sx = sampleStdDev(x);
        Double sy = sampleStdDev(y);
        if (sx == null || sy == null || sx == 0.0 || sy == 0.0) {
            return 0.0;
        }
        return cov / (sx * sy);
    }

    /**
     * Two-sided normal approximation confidence interval around {@code value}.
     */
    public static double[] normalCi(double value, double se, double z) {
        MathGuards.requireFinite(value, "value");
        MathGuards.requireNonNegative(se, "se");
        MathGuards.requireNonNegative(z, "z");
        double half = z * se;
        return new double[] {value - half, value + half};
    }

    public static double[] normalCi95(double value, double se) {
        return normalCi(value, se, SpecialFunctions.CI_95_Z);
    }
}
