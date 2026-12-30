package com.grindbandit.stats;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;

/**
 * Time-series and sequential diagnostics for detecting non-stationarity,
 * autocorrelation, and regime shifts in bandit reward streams.
 */
public final class TimeSeriesDiagnostics {

    public record ChangePointResult(
            int index,
            double statistic,
            double preMean,
            double postMean,
            boolean significantAt05) {
    }

    private TimeSeriesDiagnostics() {
    }

    public static double autocorrelation(double[] series, int lag) {
        MathGuards.requireNonEmpty(series, "series");
        MathGuards.requireFiniteVector(series, "series");
        if (lag < 0 || lag >= series.length) {
            throw new IllegalArgumentException("lag must be in [0, length)");
        }
        if (lag == 0) {
            return 1.0;
        }
        double mean = DescriptiveStats.mean(series);
        double denom = 0.0;
        for (double v : series) {
            double d = v - mean;
            denom += d * d;
        }
        if (denom <= 1e-18) {
            return 0.0;
        }
        double num = 0.0;
        for (int t = lag; t < series.length; t++) {
            num += (series[t] - mean) * (series[t - lag] - mean);
        }
        return MathGuards.clamp(num / denom, -1.0, 1.0);
    }

    public static double[] acf(double[] series, int maxLag) {
        MathGuards.requireAtLeast(maxLag, 0, "maxLag");
        int capped = Math.min(maxLag, series.length - 1);
        double[] out = new double[capped + 1];
        for (int k = 0; k <= capped; k++) {
            out[k] = autocorrelation(series, k);
        }
        return out;
    }

    /**
     * Ljung-Box Q statistic and p-value testing joint zero autocorrelation up to maxLag.
     */
    public static HypothesisTests.TestResult ljungBox(double[] series, int maxLag) {
        MathGuards.requirePositiveInt(maxLag, "maxLag");
        int n = series.length;
        if (maxLag >= n) {
            throw new IllegalArgumentException("maxLag must be < series.length");
        }
        double q = 0.0;
        for (int k = 1; k <= maxLag; k++) {
            double r = autocorrelation(series, k);
            q += (r * r) / (n - k);
        }
        q *= n * (n + 2.0);
        double pVal = 1.0 - ProbabilityDistributions.chiSquaredCdf(q, maxLag);
        return new HypothesisTests.TestResult(
                "ljung_box",
                q,
                MathGuards.clamp(pVal, 0.0, 1.0),
                maxLag,
                q,
                Double.NaN,
                Double.NaN,
                pVal < 0.05);
    }

    /**
     * Simple rolling mean with expanding window for the leading positions.
     */
    public static double[] rollingMean(double[] series, int window) {
        MathGuards.requireNonEmpty(series, "series");
        MathGuards.requireFiniteVector(series, "series");
        MathGuards.requirePositiveInt(window, "window");
        double[] out = new double[series.length];
        double sum = 0.0;
        for (int i = 0; i < series.length; i++) {
            sum += series[i];
            if (i >= window) {
                sum -= series[i - window];
            }
            int count = Math.min(i + 1, window);
            out[i] = sum / count;
        }
        return out;
    }

    /**
     * Exponentially weighted moving average (EWMA).
     */
    public static double[] ewma(double[] series, double alpha) {
        MathGuards.requireNonEmpty(series, "series");
        MathGuards.requireFiniteVector(series, "series");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        double[] out = new double[series.length];
        out[0] = series[0];
        for (int i = 1; i < series.length; i++) {
            out[i] = alpha * series[i] + (1.0 - alpha) * out[i - 1];
        }
        return out;
    }

    /**
     * Single-changepoint CUSUM test for a mean shift in a sequence.
     */
    public static ChangePointResult cusumChangePoint(double[] series) {
        MathGuards.requireNonEmpty(series, "series");
        MathGuards.requireFiniteVector(series, "series");
        int n = series.length;
        if (n < 4) {
            double m = DescriptiveStats.mean(series);
            return new ChangePointResult(0, 0.0, m, m, false);
        }
        double mean = DescriptiveStats.mean(series);
        double sd = DescriptiveStats.sampleStdDev(series);
        if (sd <= 1e-15) {
            return new ChangePointResult(0, 0.0, mean, mean, false);
        }
        double running = 0.0;
        double maxAbs = -1.0;
        int bestIdx = 0;
        for (int i = 0; i < n - 1; i++) {
            running += series[i] - mean;
            double stat = Math.abs(running) / (sd * Math.sqrt(n));
            if (stat > maxAbs) {
                maxAbs = stat;
                bestIdx = i + 1;
            }
        }
        double pre = 0.0;
        for (int i = 0; i < bestIdx; i++) {
            pre += series[i];
        }
        pre /= Math.max(1, bestIdx);
        double post = 0.0;
        for (int i = bestIdx; i < n; i++) {
            post += series[i];
        }
        post /= Math.max(1, n - bestIdx);
        // Brownian bridge asymptotic 95% critical value is ~1.358
        return new ChangePointResult(bestIdx, maxAbs, pre, post, maxAbs > 1.358);
    }

    /**
     * Wald-Wolfowitz runs test around the median for randomness.
     */
    public static HypothesisTests.TestResult runsTest(double[] series) {
        MathGuards.requireNonEmpty(series, "series");
        MathGuards.requireFiniteVector(series, "series");
        double med = DescriptiveStats.median(series);
        int nPos = 0;
        int nNeg = 0;
        int runs = 0;
        int prevSign = 0;
        for (double v : series) {
            if (v == med) {
                continue;
            }
            int sign = v > med ? 1 : -1;
            if (sign > 0) {
                nPos++;
            } else {
                nNeg++;
            }
            if (sign != prevSign) {
                runs++;
                prevSign = sign;
            }
        }
        int total = nPos + nNeg;
        if (total < 2 || nPos == 0 || nNeg == 0) {
            return new HypothesisTests.TestResult("runs_test", runs, 1.0, Double.POSITIVE_INFINITY, runs, Double.NaN, Double.NaN, false);
        }
        double expected = (2.0 * nPos * nNeg) / total + 1.0;
        double var = (2.0 * nPos * nNeg * (2.0 * nPos * nNeg - total))
                / ((double) total * total * (total - 1.0));
        double z = var <= 0.0 ? 0.0 : (runs - expected) / Math.sqrt(var);
        double pVal = var <= 0.0 ? 1.0 : 2.0 * (1.0 - SpecialFunctions.normCdf(Math.abs(z)));
        return new HypothesisTests.TestResult(
                "runs_test",
                z,
                MathGuards.clamp(pVal, 0.0, 1.0),
                Double.POSITIVE_INFINITY,
                runs,
                Double.NaN,
                Double.NaN,
                pVal < 0.05);
    }
}
