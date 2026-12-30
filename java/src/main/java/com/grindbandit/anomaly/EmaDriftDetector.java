package com.grindbandit.anomaly;

/**
 * Two-timescale exponential moving average (EMA) drift detector comparing a
 * responsive short-horizon mean against a stable baseline mean.
 */
public final class EmaDriftDetector {

    private final double alphaFast;
    private final double alphaSlow;
    private final double alertThreshold;
    private boolean initialized;
    private double fast;
    private double slow;

    public EmaDriftDetector(double alphaFast, double alphaSlow, double alertThreshold) {
        this.alphaFast = Math.max(0.01, Math.min(1.0, alphaFast));
        this.alphaSlow = Math.max(0.001, Math.min(this.alphaFast, alphaSlow));
        this.alertThreshold = Math.max(1e-6, alertThreshold);
    }

    public boolean observe(double value) {
        if (!initialized) {
            fast = value;
            slow = value;
            initialized = true;
            return false;
        }
        fast = alphaFast * value + (1.0 - alphaFast) * fast;
        slow = alphaSlow * value + (1.0 - alphaSlow) * slow;
        return Math.abs(fast - slow) > alertThreshold;
    }

    public double driftMagnitude() {
        return initialized ? Math.abs(fast - slow) : 0.0;
    }

    public double fastMean() { return fast; }
    public double slowMean() { return slow; }
}
