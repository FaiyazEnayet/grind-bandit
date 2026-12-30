package com.grindbandit.timeseries;

import com.grindbandit.math.MathGuards;

/**
 * Scalar 1D Kalman filter for online tracking of drifting bandit arm means
 * or learner ability trajectories under Gaussian process and observation noise.
 */
public final class KalmanFilter1D {

    private double mean;
    private double variance;
    private final double processNoiseQ;
    private final double measurementNoiseR;
    private long updates;

    public KalmanFilter1D(double initialMean, double initialVariance, double processNoiseQ, double measurementNoiseR) {
        this.mean = MathGuards.requireFinite(initialMean, "initialMean");
        this.variance = MathGuards.requirePositive(initialVariance, "initialVariance");
        this.processNoiseQ = MathGuards.requireNonNegative(processNoiseQ, "processNoiseQ");
        this.measurementNoiseR = MathGuards.requirePositive(measurementNoiseR, "measurementNoiseR");
    }

    public double update(double observation) {
        MathGuards.requireFinite(observation, "observation");
        // Predict step
        double predMean = mean;
        double predVar = variance + processNoiseQ;
        // Update step
        double gain = predVar / (predVar + measurementNoiseR);
        this.mean = predMean + gain * (observation - predMean);
        this.variance = (1.0 - gain) * predVar;
        this.updates++;
        return this.mean;
    }

    public double[] filterSeries(double[] observations) {
        MathGuards.requireNonEmpty(observations, "observations");
        double[] out = new double[observations.length];
        for (int i = 0; i < observations.length; i++) {
            out[i] = update(observations[i]);
        }
        return out;
    }

    public double mean() {
        return mean;
    }

    public double variance() {
        return variance;
    }

    public double stdDev() {
        return Math.sqrt(variance);
    }

    public long updates() {
        return updates;
    }
}
