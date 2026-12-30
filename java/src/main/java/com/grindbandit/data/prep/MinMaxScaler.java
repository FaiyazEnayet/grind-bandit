package com.grindbandit.data.prep;

/**
 * Scales feature columns linearly into a configurable [low, high] interval,
 * defaulting to [0, 1] with constant-column protection.
 */
public final class MinMaxScaler {

    private final double targetLow;
    private final double targetHigh;
    private double[] mins = new double[0];
    private double[] maxs = new double[0];
    private boolean fitted;

    public MinMaxScaler() {
        this(0.0, 1.0);
    }

    public MinMaxScaler(double targetLow, double targetHigh) {
        this.targetLow = targetLow;
        this.targetHigh = targetHigh;
    }

    public MinMaxScaler fit(double[][] matrix) {
        int n = matrix.length;
        int d = matrix[0].length;
        mins = new double[d];
        maxs = new double[d];
        for (int j = 0; j < d; j++) {
            double lo = Double.POSITIVE_INFINITY;
            double hi = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < n; i++) {
                lo = Math.min(lo, matrix[i][j]);
                hi = Math.max(hi, matrix[i][j]);
            }
            mins[j] = lo;
            maxs[j] = hi;
        }
        fitted = true;
        return this;
    }

    public double[][] transform(double[][] matrix) {
        if (!fitted) throw new IllegalStateException("MinMaxScaler must be fitted first");
        int n = matrix.length;
        int d = mins.length;
        double spanTarget = targetHigh - targetLow;
        double[][] out = new double[n][d];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < d; j++) {
                double span = maxs[j] - mins[j];
                double norm = span <= 1e-12 ? 0.0 : (matrix[i][j] - mins[j]) / span;
                out[i][j] = targetLow + norm * spanTarget;
            }
        }
        return out;
    }

    public double[][] fitTransform(double[][] matrix) {
        return fit(matrix).transform(matrix);
    }
}
