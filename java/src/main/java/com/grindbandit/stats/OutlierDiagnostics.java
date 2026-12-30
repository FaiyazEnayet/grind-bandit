package com.grindbandit.stats;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Outlier and heavy-tail diagnostics for importance weights, rewards, and residuals.
 */
public final class OutlierDiagnostics {

    public record OutlierReport(
            String method,
            int totalCount,
            int outlierCount,
            double outlierRate,
            double lowerThreshold,
            double upperThreshold,
            int[] outlierIndices) {
    }

    private OutlierDiagnostics() {
    }

    public static double medianAbsoluteDeviation(double[] values) {
        MathGuards.requireNonEmpty(values, "values");
        MathGuards.requireFiniteVector(values, "values");
        double med = DescriptiveStats.median(values);
        double[] absDev = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            absDev[i] = Math.abs(values[i] - med);
        }
        return DescriptiveStats.median(absDev);
    }

    public static OutlierReport iqrFences(double[] values, double multiplier) {
        MathGuards.requireNonEmpty(values, "values");
        MathGuards.requireFiniteVector(values, "values");
        MathGuards.requirePositive(multiplier, "multiplier");
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        double q1 = DescriptiveStats.percentileSorted(sorted, 25.0);
        double q3 = DescriptiveStats.percentileSorted(sorted, 75.0);
        double iqr = q3 - q1;
        double lo = q1 - multiplier * iqr;
        double hi = q3 + multiplier * iqr;
        return flagOutside(values, lo, hi, "iqr_fence");
    }

    public static OutlierReport modifiedZScore(double[] values, double threshold) {
        MathGuards.requireNonEmpty(values, "values");
        MathGuards.requireFiniteVector(values, "values");
        MathGuards.requirePositive(threshold, "threshold");
        double med = DescriptiveStats.median(values);
        double mad = medianAbsoluteDeviation(values);
        if (mad <= 1e-15) {
            return flagOutside(values, med, med, "modified_zscore");
        }
        double scale = mad / 0.6744897501960817;
        double lo = med - threshold * scale;
        double hi = med + threshold * scale;
        return flagOutside(values, lo, hi, "modified_zscore");
    }

    public static OutlierReport zScore(double[] values, double threshold) {
        MathGuards.requireNonEmpty(values, "values");
        MathGuards.requireFiniteVector(values, "values");
        MathGuards.requirePositive(threshold, "threshold");
        if (values.length < 2) {
            return new OutlierReport("zscore", values.length, 0, 0.0, values[0], values[0], new int[0]);
        }
        double mean = DescriptiveStats.mean(values);
        double sd = DescriptiveStats.sampleStdDev(values);
        if (sd <= 1e-15) {
            return flagOutside(values, mean, mean, "zscore");
        }
        return flagOutside(values, mean - threshold * sd, mean + threshold * sd, "zscore");
    }

    /**
     * Winsorizes a vector to the specified lower and upper percentiles.
     */
    public static double[] winsorize(double[] values, double lowerPct, double upperPct) {
        MathGuards.requireNonEmpty(values, "values");
        MathGuards.requireFiniteVector(values, "values");
        if (lowerPct < 0.0 || upperPct > 100.0 || lowerPct > upperPct) {
            throw new IllegalArgumentException("Invalid percentile bounds: " + lowerPct + ", " + upperPct);
        }
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        double lo = DescriptiveStats.percentileSorted(sorted, lowerPct);
        double hi = DescriptiveStats.percentileSorted(sorted, upperPct);
        double[] out = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            out[i] = MathGuards.clamp(values[i], lo, hi);
        }
        return out;
    }

    /**
     * Excess kurtosis (0 for normal, positive for heavy tails).
     */
    public static double excessKurtosis(double[] values) {
        MathGuards.requireNonEmpty(values, "values");
        MathGuards.requireFiniteVector(values, "values");
        if (values.length < 4) {
            return 0.0;
        }
        double mean = DescriptiveStats.mean(values);
        double m2 = 0.0;
        double m4 = 0.0;
        for (double v : values) {
            double d = v - mean;
            double d2 = d * d;
            m2 += d2;
            m4 += d2 * d2;
        }
        m2 /= values.length;
        m4 /= values.length;
        if (m2 <= 1e-18) {
            return 0.0;
        }
        return m4 / (m2 * m2) - 3.0;
    }

    /**
     * Sample skewness (0 for symmetric distributions).
     */
    public static double skewness(double[] values) {
        MathGuards.requireNonEmpty(values, "values");
        MathGuards.requireFiniteVector(values, "values");
        if (values.length < 3) {
            return 0.0;
        }
        double mean = DescriptiveStats.mean(values);
        double m2 = 0.0;
        double m3 = 0.0;
        for (double v : values) {
            double d = v - mean;
            m2 += d * d;
            m3 += d * d * d;
        }
        m2 /= values.length;
        m3 /= values.length;
        if (m2 <= 1e-18) {
            return 0.0;
        }
        return m3 / Math.pow(m2, 1.5);
    }

    private static OutlierReport flagOutside(double[] values, double lo, double hi, String method) {
        List<Integer> idx = new ArrayList<>();
        for (int i = 0; i < values.length; i++) {
            if (values[i] < lo || values[i] > hi) {
                idx.add(i);
            }
        }
        int[] indices = new int[idx.size()];
        for (int i = 0; i < idx.size(); i++) {
            indices[i] = idx.get(i);
        }
        double rate = (double) indices.length / values.length;
        return new OutlierReport(method, values.length, indices.length, rate, lo, hi, indices);
    }
}
