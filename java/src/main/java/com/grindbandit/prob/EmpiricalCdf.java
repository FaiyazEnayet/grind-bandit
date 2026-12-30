package com.grindbandit.prob;

import java.util.Arrays;

/**
 * Empirical cumulative distribution function (ECDF) with exact quantile
 * lookup, two-sample Kolmogorov-Smirnov statistic, and survival queries.
 */
public final class EmpiricalCdf {

    private final double[] sorted;

    public EmpiricalCdf(double[] samples) {
        if (samples == null || samples.length == 0) {
            throw new IllegalArgumentException("samples must be non-empty");
        }
        this.sorted = samples.clone();
        Arrays.sort(this.sorted);
    }

    public double evaluate(double x) {
        int n = sorted.length;
        if (x < sorted[0]) return 0.0;
        if (x >= sorted[n - 1]) return 1.0;
        int lo = 0;
        int hi = n;
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            if (sorted[mid] <= x) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return (double) lo / n;
    }

    public double quantile(double p) {
        double q = Math.max(0.0, Math.min(1.0, p));
        double pos = q * (sorted.length - 1);
        int lo = (int) Math.floor(pos);
        int hi = (int) Math.ceil(pos);
        return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
    }

    public double survival(double x) {
        return 1.0 - evaluate(x);
    }

    public static double ksStatistic(EmpiricalCdf a, EmpiricalCdf b) {
        int i = 0;
        int j = 0;
        int na = a.sorted.length;
        int nb = b.sorted.length;
        double maxDiff = 0.0;
        while (i < na && j < nb) {
            double val = Math.min(a.sorted[i], b.sorted[j]);
            while (i < na && a.sorted[i] <= val) i++;
            while (j < nb && b.sorted[j] <= val) j++;
            double diff = Math.abs((double) i / na - (double) j / nb);
            if (diff > maxDiff) maxDiff = diff;
        }
        return maxDiff;
    }
}
