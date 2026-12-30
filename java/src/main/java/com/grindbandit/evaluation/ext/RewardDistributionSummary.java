package com.grindbandit.evaluation.ext;

import java.util.Arrays;

/**
 * Computes comprehensive descriptive statistics for logged reward vectors:
 * mean, variance, standard deviation, min, max, median, IQR, p05, p95, and zero fraction.
 */
public final class RewardDistributionSummary {

    public final int count;
    public final double mean;
    public final double stdDev;
    public final double min;
    public final double max;
    public final double p05;
    public final double median;
    public final double p95;
    public final double iqr;
    public final double zeroFraction;

    private RewardDistributionSummary(int count, double mean, double stdDev, double min, double max,
                                      double p05, double median, double p95, double iqr, double zeroFraction) {
        this.count = count;
        this.mean = mean;
        this.stdDev = stdDev;
        this.min = min;
        this.max = max;
        this.p05 = p05;
        this.median = median;
        this.p95 = p95;
        this.iqr = iqr;
        this.zeroFraction = zeroFraction;
    }

    public static RewardDistributionSummary summarize(double[] values) {
        if (values == null || values.length == 0) {
            return new RewardDistributionSummary(0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        }
        int n = values.length;
        double[] sorted = Arrays.copyOf(values, n);
        Arrays.sort(sorted);
        double sum = 0.0;
        int zeros = 0;
        for (double v : values) {
            sum += v;
            if (Math.abs(v) <= 1e-15) zeros++;
        }
        double mean = sum / n;
        double ss = 0.0;
        for (double v : values) {
            double d = v - mean;
            ss += d * d;
        }
        double std = n > 1 ? Math.sqrt(ss / (n - 1)) : 0.0;
        double q25 = quantile(sorted, 0.25);
        double q75 = quantile(sorted, 0.75);
        return new RewardDistributionSummary(
                n, mean, std, sorted[0], sorted[n - 1],
                quantile(sorted, 0.05), quantile(sorted, 0.5), quantile(sorted, 0.95),
                q75 - q25, (double) zeros / n);
    }

    private static double quantile(double[] sorted, double q) {
        double pos = q * (sorted.length - 1);
        int lo = (int) Math.floor(pos);
        int hi = (int) Math.ceil(pos);
        if (lo == hi) return sorted[lo];
        double w = pos - lo;
        return sorted[lo] * (1.0 - w) + sorted[hi] * w;
    }
}
