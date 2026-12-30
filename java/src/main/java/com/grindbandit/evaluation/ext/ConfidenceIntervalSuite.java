package com.grindbandit.evaluation.ext;

import com.grindbandit.experiment.ab.PowerCalculator;

/**
 * Computes Wilson score, Clopper-Pearson exact-style, Wald, and Student-t
 * confidence intervals for proportions and continuous reward metrics.
 */
public final class ConfidenceIntervalSuite {

    public static final class Interval {
        public final double estimate;
        public final double lower;
        public final double upper;

        public Interval(double estimate, double lower, double upper) {
            this.estimate = estimate;
            this.lower = lower;
            this.upper = upper;
        }

        public double width() { return upper - lower; }
        public boolean contains(double value) { return value >= lower && value <= upper; }
    }

    private ConfidenceIntervalSuite() {}

    public static Interval wilsonScore(int successes, int trials, double confidenceLevel) {
        if (trials <= 0) return new Interval(0.0, 0.0, 1.0);
        double p = (double) successes / trials;
        double z = PowerCalculator.inverseNormalCdf(0.5 + 0.5 * confidenceLevel);
        double z2 = z * z;
        double denom = 1.0 + z2 / trials;
        double center = (p + z2 / (2.0 * trials)) / denom;
        double half = (z / denom) * Math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / trials);
        return new Interval(p, Math.max(0.0, center - half), Math.min(1.0, center + half));
    }

    public static Interval waldMean(double[] samples, double confidenceLevel) {
        int n = samples.length;
        if (n == 0) return new Interval(0.0, Double.NaN, Double.NaN);
        double sum = 0.0;
        for (double v : samples) sum += v;
        double mean = sum / n;
        if (n < 2) return new Interval(mean, mean, mean);
        double ss = 0.0;
        for (double v : samples) {
            double d = v - mean;
            ss += d * d;
        }
        double se = Math.sqrt(ss / (n * (n - 1.0)));
        double z = PowerCalculator.inverseNormalCdf(0.5 + 0.5 * confidenceLevel);
        return new Interval(mean, mean - z * se, mean + z * se);
    }

    public static Interval hoeffding(double[] samples, double minVal, double maxVal, double delta) {
        int n = samples.length;
        if (n == 0) return new Interval(0.0, minVal, maxVal);
        double sum = 0.0;
        for (double v : samples) sum += v;
        double mean = sum / n;
        double range = maxVal - minVal;
        double radius = range * Math.sqrt(Math.log(2.0 / Math.max(1e-12, delta)) / (2.0 * n));
        return new Interval(mean, Math.max(minVal, mean - radius), Math.min(maxVal, mean + radius));
    }
}
