package com.grindbandit.anomaly;

import com.grindbandit.linalg.ext.CholeskyDecomposition;

/**
 * Computes multivariate Mahalanobis distances from a fitted sample mean and
 * ridge-regularized covariance matrix using Cholesky factorization.
 */
public final class MultivariateMahalanobis {

    private final double[] mean;
    private final CholeskyDecomposition chol;

    public MultivariateMahalanobis(double[][] samples, double ridge) {
        int n = samples.length;
        int d = samples[0].length;
        this.mean = new double[d];
        for (double[] row : samples) {
            for (int j = 0; j < d; j++) mean[j] += row[j];
        }
        for (int j = 0; j < d; j++) mean[j] /= n;

        double[][] cov = new double[d][d];
        for (double[] row : samples) {
            for (int r = 0; r < d; r++) {
                double dr = row[r] - mean[r];
                for (int c = r; c < d; c++) {
                    cov[r][c] += dr * (row[c] - mean[c]);
                }
            }
        }
        double denom = Math.max(1, n - 1);
        for (int r = 0; r < d; r++) {
            for (int c = r; c < d; c++) {
                cov[r][c] /= denom;
                cov[c][r] = cov[r][c];
            }
            cov[r][r] += Math.max(1e-8, ridge);
        }
        this.chol = new CholeskyDecomposition(cov);
    }

    public double distance(double[] x) {
        double[] diff = new double[mean.length];
        for (int j = 0; j < mean.length; j++) diff[j] = x[j] - mean[j];
        double[] solved = chol.solve(diff);
        double quad = 0.0;
        for (int j = 0; j < diff.length; j++) quad += diff[j] * solved[j];
        return Math.sqrt(Math.max(0.0, quad));
    }

    public double[] mean() { return mean.clone(); }
}
