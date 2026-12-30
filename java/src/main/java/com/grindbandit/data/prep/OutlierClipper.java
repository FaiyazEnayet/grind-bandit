package com.grindbandit.data.prep;

import java.util.Arrays;

/**
 * Winsorizes feature columns or reward vectors at lower/upper quantiles or
 * IQR fences to stabilize downstream linear and importance-weighted models.
 */
public final class OutlierClipper {

    private OutlierClipper() {}

    public static double[] winsorize(double[] values, double lowerQuantile, double upperQuantile) {
        if (values.length == 0) return new double[0];
        double[] sorted = Arrays.copyOf(values, values.length);
        Arrays.sort(sorted);
        double lo = quantileFromSorted(sorted, lowerQuantile);
        double hi = quantileFromSorted(sorted, upperQuantile);
        double[] out = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            out[i] = Math.max(lo, Math.min(hi, values[i]));
        }
        return out;
    }

    public static double[] clipIqr(double[] values, double multiplier) {
        if (values.length < 4) return Arrays.copyOf(values, values.length);
        double[] sorted = Arrays.copyOf(values, values.length);
        Arrays.sort(sorted);
        double q1 = quantileFromSorted(sorted, 0.25);
        double q3 = quantileFromSorted(sorted, 0.75);
        double iqr = q3 - q1;
        double lo = q1 - multiplier * iqr;
        double hi = q3 + multiplier * iqr;
        double[] out = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            out[i] = Math.max(lo, Math.min(hi, values[i]));
        }
        return out;
    }

    public static double quantileFromSorted(double[] sorted, double q) {
        double cq = Math.max(0.0, Math.min(1.0, q));
        double pos = cq * (sorted.length - 1);
        int lo = (int) Math.floor(pos);
        int hi = (int) Math.ceil(pos);
        if (lo == hi) return sorted[lo];
        double w = pos - lo;
        return sorted[lo] * (1.0 - w) + sorted[hi] * w;
    }
}
