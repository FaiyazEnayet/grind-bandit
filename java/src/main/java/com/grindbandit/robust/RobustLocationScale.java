package com.grindbandit.robust;

import java.util.Arrays;

/**
 * Outlier-resistant location and scale estimators: trimmed mean, Winsorized
 * mean, median absolute deviation (MAD), interquartile range, and Huber M-estimator.
 */
public final class RobustLocationScale {

    private RobustLocationScale() {}

    public static double median(double[] values) {
        double[] copy = values.clone();
        Arrays.sort(copy);
        int n = copy.length;
        if (n == 0) return Double.NaN;
        if (n % 2 == 1) return copy[n / 2];
        return 0.5 * (copy[n / 2 - 1] + copy[n / 2]);
    }

    public static double mad(double[] values, boolean scaleToNormal) {
        double med = median(values);
        double[] devs = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            devs[i] = Math.abs(values[i] - med);
        }
        double raw = median(devs);
        return scaleToNormal ? raw * 1.4826 : raw;
    }

    public static double trimmedMean(double[] values, double trimFraction) {
        double f = Math.max(0.0, Math.min(0.49, trimFraction));
        double[] copy = values.clone();
        Arrays.sort(copy);
        int n = copy.length;
        int k = (int) Math.floor(n * f);
        double sum = 0.0;
        int count = 0;
        for (int i = k; i < n - k; i++) {
            sum += copy[i];
            count++;
        }
        return count > 0 ? sum / count : 0.0;
    }

    public static double winsorizedMean(double[] values, double trimFraction) {
        double f = Math.max(0.0, Math.min(0.49, trimFraction));
        double[] copy = values.clone();
        Arrays.sort(copy);
        int n = copy.length;
        int k = (int) Math.floor(n * f);
        double lo = copy[k];
        double hi = copy[Math.max(0, n - 1 - k)];
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            double v = copy[i];
            if (v < lo) v = lo;
            if (v > hi) v = hi;
            sum += v;
        }
        return n > 0 ? sum / n : 0.0;
    }

    public static double huberLocation(double[] values, double delta, int maxIter, double tol) {
        double mu = median(values);
        double scale = Math.max(1e-6, mad(values, true));
        double k = delta * scale;
        for (int iter = 0; iter < maxIter; iter++) {
            double num = 0.0;
            double den = 0.0;
            for (double v : values) {
                double r = Math.abs(v - mu);
                double w = r <= k ? 1.0 : k / r;
                num += w * v;
                den += w;
            }
            double next = den > 0.0 ? num / den : mu;
            if (Math.abs(next - mu) <= tol) return next;
            mu = next;
        }
        return mu;
    }

    public static double iqr(double[] values) {
        double[] copy = values.clone();
        Arrays.sort(copy);
        return quantile(copy, 0.75) - quantile(copy, 0.25);
    }

    private static double quantile(double[] sorted, double q) {
        if (sorted.length == 0) return Double.NaN;
        double pos = q * (sorted.length - 1);
        int lo = (int) Math.floor(pos);
        int hi = (int) Math.ceil(pos);
        return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
    }
}
