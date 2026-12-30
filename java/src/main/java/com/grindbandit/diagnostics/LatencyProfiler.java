package com.grindbandit.diagnostics;

import java.util.Arrays;

/**
 * Tracks operation latency percentiles (p50, p95, p99, max) across bandit
 * decision and policy update paths.
 */
public final class LatencyProfiler {

    public static final class Summary {
        public final int count;
        public final double meanMicros;
        public final double p50Micros;
        public final double p95Micros;
        public final double p99Micros;
        public final double maxMicros;

        public Summary(
                int count,
                double meanMicros,
                double p50Micros,
                double p95Micros,
                double p99Micros,
                double maxMicros) {
            this.count = count;
            this.meanMicros = meanMicros;
            this.p50Micros = p50Micros;
            this.p95Micros = p95Micros;
            this.p99Micros = p99Micros;
            this.maxMicros = maxMicros;
        }
    }

    private double[] samplesMicros;
    private int size;

    public LatencyProfiler(int initialCapacity) {
        this.samplesMicros = new double[Math.max(16, initialCapacity)];
    }

    public void recordNanos(long elapsedNanos) {
        recordMicros(elapsedNanos / 1000.0);
    }

    public void recordMicros(double micros) {
        if (size == samplesMicros.length) {
            samplesMicros = Arrays.copyOf(samplesMicros, samplesMicros.length * 2);
        }
        samplesMicros[size++] = Math.max(0.0, micros);
    }

    public Summary summarize() {
        if (size == 0) {
            return new Summary(0, 0.0, 0.0, 0.0, 0.0, 0.0);
        }
        double[] copy = Arrays.copyOf(samplesMicros, size);
        Arrays.sort(copy);
        double sum = 0.0;
        for (double v : copy) sum += v;
        return new Summary(
                size,
                sum / size,
                percentile(copy, 0.50),
                percentile(copy, 0.95),
                percentile(copy, 0.99),
                copy[size - 1]);
    }

    public void reset() {
        size = 0;
    }

    private static double percentile(double[] sorted, double p) {
        if (sorted.length == 1) return sorted[0];
        double pos = p * (sorted.length - 1);
        int lo = (int) Math.floor(pos);
        int hi = (int) Math.ceil(pos);
        double frac = pos - lo;
        return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
    }
}
