package com.grindbandit.signal;

/**
 * Autocorrelation, cross-correlation, and peak-detection utilities for
 * diagnosing periodicity and lag dependencies in policy reward streams.
 */
public final class CorrelationAnalysis {

    private CorrelationAnalysis() {}

    public static double[] autocorrelation(double[] series, int maxLag) {
        int n = series.length;
        int lags = Math.max(0, Math.min(maxLag, n - 1));
        double mean = 0.0;
        for (double v : series) mean += v;
        mean /= n;

        double denom = 0.0;
        for (double v : series) {
            double d = v - mean;
            denom += d * d;
        }
        double[] acf = new double[lags + 1];
        acf[0] = 1.0;
        if (denom <= 1e-15) return acf;

        for (int lag = 1; lag <= lags; lag++) {
            double num = 0.0;
            for (int t = lag; t < n; t++) {
                num += (series[t] - mean) * (series[t - lag] - mean);
            }
            acf[lag] = num / denom;
        }
        return acf;
    }

    public static int[] findLocalPeaks(double[] series, double minProminence) {
        int n = series.length;
        int[] temp = new int[n];
        int count = 0;
        for (int i = 1; i < n - 1; i++) {
            if (series[i] > series[i - 1] && series[i] > series[i + 1]) {
                double base = Math.max(series[i - 1], series[i + 1]);
                if (series[i] - base >= minProminence) {
                    temp[count++] = i;
                }
            }
        }
        int[] peaks = new int[count];
        System.arraycopy(temp, 0, peaks, 0, count);
        return peaks;
    }
}
