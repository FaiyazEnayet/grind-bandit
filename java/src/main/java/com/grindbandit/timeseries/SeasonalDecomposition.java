package com.grindbandit.timeseries;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;

/**
 * Classical additive seasonal decomposition (trend + seasonal + residual)
 * using centered moving averages for detecting weekday or session cycles.
 */
public final class SeasonalDecomposition {

    public record Decomposition(double[] trend, double[] seasonal, double[] residual, int period) {
    }

    private SeasonalDecomposition() {
    }

    public static Decomposition additive(double[] series, int period) {
        MathGuards.requireNonEmpty(series, "series");
        MathGuards.requireAtLeast(period, 2, "period");
        int n = series.length;
        if (n < period * 2) {
            throw new IllegalArgumentException("Series length must be at least 2 * period");
        }
        double[] trend = new double[n];
        int half = period / 2;
        for (int t = 0; t < n; t++) {
            int lo = Math.max(0, t - half);
            int hi = Math.min(n - 1, t + half);
            double sum = 0.0;
            for (int k = lo; k <= hi; k++) {
                sum += series[k];
            }
            trend[t] = sum / (hi - lo + 1);
        }

        double[] seasonSums = new double[period];
        int[] seasonCounts = new int[period];
        for (int t = 0; t < n; t++) {
            int s = t % period;
            seasonSums[s] += (series[t] - trend[t]);
            seasonCounts[s]++;
        }
        double[] seasonPattern = new double[period];
        for (int s = 0; s < period; s++) {
            seasonPattern[s] = seasonCounts[s] == 0 ? 0.0 : seasonSums[s] / seasonCounts[s];
        }
        double patternMean = DescriptiveStats.mean(seasonPattern);
        for (int s = 0; s < period; s++) {
            seasonPattern[s] -= patternMean;
        }

        double[] seasonal = new double[n];
        double[] residual = new double[n];
        for (int t = 0; t < n; t++) {
            seasonal[t] = seasonPattern[t % period];
            residual[t] = series[t] - trend[t] - seasonal[t];
        }
        return new Decomposition(trend, seasonal, residual, period);
    }
}
