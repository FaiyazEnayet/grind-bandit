package com.grindbandit.timeseries;

import com.grindbandit.math.MathGuards;

/**
 * Simple Exponential Smoothing (SES) and Holt's Linear Trend smoothing for
 * forecasting reward rates, session volume, and learner engagement metrics.
 */
public final class ExponentialSmoothing {

    public record ForecastResult(double[] fitted, double[] forecast, double rmse) {
    }

    private ExponentialSmoothing() {
    }

    public static ForecastResult simple(double[] series, double alpha, int horizon) {
        MathGuards.requireNonEmpty(series, "series");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        MathGuards.requirePositiveInt(horizon, "horizon");
        int n = series.length;
        double[] fitted = new double[n];
        double level = series[0];
        fitted[0] = level;
        double sse = 0.0;
        for (int t = 1; t < n; t++) {
            double err = series[t] - level;
            sse += err * err;
            level = alpha * series[t] + (1.0 - alpha) * level;
            fitted[t] = level;
        }
        double[] fc = new double[horizon];
        java.util.Arrays.fill(fc, level);
        return new ForecastResult(fitted, fc, Math.sqrt(sse / Math.max(1, n - 1)));
    }

    public static ForecastResult holtLinear(double[] series, double alpha, double beta, int horizon) {
        MathGuards.requireNonEmpty(series, "series");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        MathGuards.requireOpenInterval(beta, 0.0, 1.0, "beta");
        MathGuards.requirePositiveInt(horizon, "horizon");
        int n = series.length;
        if (n < 2) {
            return simple(series, alpha, horizon);
        }
        double[] fitted = new double[n];
        double level = series[0];
        double trend = series[1] - series[0];
        fitted[0] = level;
        double sse = 0.0;
        for (int t = 1; t < n; t++) {
            double pred = level + trend;
            double err = series[t] - pred;
            sse += err * err;
            double prevLevel = level;
            level = alpha * series[t] + (1.0 - alpha) * (level + trend);
            trend = beta * (level - prevLevel) + (1.0 - beta) * trend;
            fitted[t] = level + trend;
        }
        double[] fc = new double[horizon];
        for (int h = 0; h < horizon; h++) {
            fc[h] = level + (h + 1) * trend;
        }
        return new ForecastResult(fitted, fc, Math.sqrt(sse / Math.max(1, n - 1)));
    }
}
