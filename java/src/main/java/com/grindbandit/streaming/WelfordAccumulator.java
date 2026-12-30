package com.grindbandit.streaming;

import com.grindbandit.math.MathGuards;

/**
 * Single-pass numerically stable accumulator computing count, mean, variance,
 * standard deviation, skewness, kurtosis, min, max, and parallel merge (Chan et al.).
 */
public final class WelfordAccumulator {

    private long n;
    private double m1;
    private double m2;
    private double m3;
    private double m4;
    private double min = Double.POSITIVE_INFINITY;
    private double max = Double.NEGATIVE_INFINITY;

    public WelfordAccumulator() {
    }

    public void add(double x) {
        MathGuards.requireFinite(x, "x");
        long n1 = n;
        n++;
        double delta = x - m1;
        double deltaN = delta / n;
        double deltaN2 = deltaN * deltaN;
        double term1 = delta * deltaN * n1;
        m1 += deltaN;
        m4 += term1 * deltaN2 * (n * n - 3 * n + 3) + 6 * deltaN2 * m2 - 4 * deltaN * m3;
        m3 += term1 * deltaN * (n - 2) - 3 * deltaN * m2;
        m2 += term1;
        if (x < min) {
            min = x;
        }
        if (x > max) {
            max = x;
        }
    }

    public void addAll(double[] values) {
        MathGuards.requireNonNull(values, "values");
        for (double v : values) {
            add(v);
        }
    }

    public void merge(WelfordAccumulator other) {
        if (other.n == 0) {
            return;
        }
        if (this.n == 0) {
            this.n = other.n;
            this.m1 = other.m1;
            this.m2 = other.m2;
            this.m3 = other.m3;
            this.m4 = other.m4;
            this.min = other.min;
            this.max = other.max;
            return;
        }
        long nA = this.n;
        long nB = other.n;
        long combinedN = nA + nB;
        double delta = other.m1 - this.m1;
        double delta2 = delta * delta;
        double delta3 = delta * delta2;
        double delta4 = delta2 * delta2;

        double newM1 = (nA * this.m1 + nB * other.m1) / combinedN;
        double newM2 = this.m2 + other.m2 + delta2 * nA * nB / combinedN;
        double newM3 = this.m3 + other.m3
                + delta3 * nA * nB * (nA - nB) / ((double) combinedN * combinedN)
                + 3.0 * delta * (nA * other.m2 - nB * this.m2) / combinedN;
        double newM4 = this.m4 + other.m4
                + delta4 * nA * nB * (nA * nA - nA * nB + nB * nB)
                / ((double) combinedN * combinedN * combinedN)
                + 6.0 * delta2 * (nA * nA * other.m2 + nB * nB * this.m2) / ((double) combinedN * combinedN)
                + 4.0 * delta * (nA * other.m3 - nB * this.m3) / combinedN;

        this.n = combinedN;
        this.m1 = newM1;
        this.m2 = newM2;
        this.m3 = newM3;
        this.m4 = newM4;
        this.min = Math.min(this.min, other.min);
        this.max = Math.max(this.max, other.max);
    }

    public long count() {
        return n;
    }

    public double mean() {
        return n == 0 ? Double.NaN : m1;
    }

    public double sampleVariance() {
        return n < 2 ? Double.NaN : m2 / (n - 1);
    }

    public double populationVariance() {
        return n == 0 ? Double.NaN : m2 / n;
    }

    public double sampleStdDev() {
        return n < 2 ? Double.NaN : Math.sqrt(sampleVariance());
    }

    public double standardError() {
        return n < 2 ? Double.NaN : sampleStdDev() / Math.sqrt(n);
    }

    public double skewness() {
        if (n < 3 || m2 <= 1e-18) {
            return 0.0;
        }
        return Math.sqrt(n) * m3 / Math.pow(m2, 1.5);
    }

    public double excessKurtosis() {
        if (n < 4 || m2 <= 1e-18) {
            return 0.0;
        }
        return (n * m4) / (m2 * m2) - 3.0;
    }

    public double min() {
        return n == 0 ? Double.NaN : min;
    }

    public double max() {
        return n == 0 ? Double.NaN : max;
    }
}
