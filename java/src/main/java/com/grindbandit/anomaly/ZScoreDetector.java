package com.grindbandit.anomaly;

/**
 * Streaming and batch z-score anomaly detector backed by Welford's online
 * variance recurrence for numerical stability.
 */
public final class ZScoreDetector {

    private final double threshold;
    private long count;
    private double mean;
    private double m2;

    public ZScoreDetector(double threshold) {
        this.threshold = Math.max(0.1, threshold);
    }

    public double updateAndScore(double value) {
        double score = score(value);
        count++;
        double delta = value - mean;
        mean += delta / count;
        double delta2 = value - mean;
        m2 += delta * delta2;
        return score;
    }

    public double score(double value) {
        if (count < 2) return 0.0;
        double std = Math.sqrt(m2 / (count - 1));
        if (std <= 1e-15) return 0.0;
        return Math.abs(value - mean) / std;
    }

    public boolean isAnomaly(double value) {
        return score(value) > threshold;
    }

    public double mean() { return mean; }
    public double stdDev() { return count < 2 ? 0.0 : Math.sqrt(m2 / (count - 1)); }
    public long count() { return count; }
}
