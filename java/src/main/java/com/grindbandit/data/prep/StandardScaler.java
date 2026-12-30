package com.grindbandit.data.prep;

/**
 * Column-wise z-score standardization (mean 0, unit variance) with safe handling
 * for constant columns and exact inverse transform.
 */
public final class StandardScaler {

    private double[] means = new double[0];
    private double[] stds = new double[0];
    private boolean fitted;

    public StandardScaler fit(double[][] matrix) {
        if (matrix == null || matrix.length == 0) {
            throw new IllegalArgumentException("Matrix must be non-empty");
        }
        int n = matrix.length;
        int d = matrix[0].length;
        means = new double[d];
        stds = new double[d];

        for (int j = 0; j < d; j++) {
            double sum = 0.0;
            for (int i = 0; i < n; i++) sum += matrix[i][j];
            means[j] = sum / n;
            double ss = 0.0;
            for (int i = 0; i < n; i++) {
                double diff = matrix[i][j] - means[j];
                ss += diff * diff;
            }
            double std = Math.sqrt(ss / n);
            stds[j] = std <= 1e-12 ? 1.0 : std;
        }
        fitted = true;
        return this;
    }

    public double[][] transform(double[][] matrix) {
        if (!fitted) throw new IllegalStateException("StandardScaler must be fitted first");
        int n = matrix.length;
        int d = means.length;
        double[][] out = new double[n][d];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < d; j++) {
                out[i][j] = (matrix[i][j] - means[j]) / stds[j];
            }
        }
        return out;
    }

    public double[][] inverseTransform(double[][] scaled) {
        if (!fitted) throw new IllegalStateException("StandardScaler must be fitted first");
        int n = scaled.length;
        int d = means.length;
        double[][] out = new double[n][d];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < d; j++) {
                out[i][j] = scaled[i][j] * stds[j] + means[j];
            }
        }
        return out;
    }

    public double[][] fitTransform(double[][] matrix) {
        return fit(matrix).transform(matrix);
    }

    public double[] means() { return means.clone(); }
    public double[] stds() { return stds.clone(); }
}
