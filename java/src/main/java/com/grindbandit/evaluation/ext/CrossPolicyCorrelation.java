package com.grindbandit.evaluation.ext;

/**
 * Computes pairwise Pearson correlation matrices across policy reward or
 * action-propensity series to quantify ensemble diversity.
 */
public final class CrossPolicyCorrelation {

    private CrossPolicyCorrelation() {}

    public static double pearson(double[] x, double[] y) {
        int n = Math.min(x.length, y.length);
        if (n < 2) return 0.0;
        double mx = 0.0, my = 0.0;
        for (int i = 0; i < n; i++) {
            mx += x[i];
            my += y[i];
        }
        mx /= n;
        my /= n;
        double num = 0.0, vx = 0.0, vy = 0.0;
        for (int i = 0; i < n; i++) {
            double dx = x[i] - mx;
            double dy = y[i] - my;
            num += dx * dy;
            vx += dx * dx;
            vy += dy * dy;
        }
        double denom = Math.sqrt(vx * vy);
        return denom <= 1e-15 ? 0.0 : num / denom;
    }

    public static double[][] correlationMatrix(double[][] series) {
        int k = series.length;
        double[][] mat = new double[k][k];
        for (int i = 0; i < k; i++) {
            mat[i][i] = 1.0;
            for (int j = i + 1; j < k; j++) {
                double c = pearson(series[i], series[j]);
                mat[i][j] = c;
                mat[j][i] = c;
            }
        }
        return mat;
    }

    public static double meanOffDiagonal(double[][] matrix) {
        int k = matrix.length;
        if (k < 2) return 0.0;
        double sum = 0.0;
        int count = 0;
        for (int i = 0; i < k; i++) {
            for (int j = i + 1; j < k; j++) {
                sum += matrix[i][j];
                count++;
            }
        }
        return sum / count;
    }
}
