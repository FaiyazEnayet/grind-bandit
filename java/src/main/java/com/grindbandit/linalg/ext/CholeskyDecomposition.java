package com.grindbandit.linalg.ext;

/**
 * Cholesky factorization A = L * L^T for symmetric positive-definite matrices,
 * supporting linear solves, log-determinant computation, and inversion.
 */
public final class CholeskyDecomposition {

    private final double[][] lower;
    private final int n;

    public CholeskyDecomposition(double[][] matrix) {
        this.n = matrix.length;
        this.lower = new double[n][n];
        for (int i = 0; i < n; i++) {
            if (matrix[i].length != n) {
                throw new IllegalArgumentException("Matrix must be square");
            }
            for (int j = 0; j <= i; j++) {
                double sum = 0.0;
                for (int k = 0; k < j; k++) {
                    sum += lower[i][k] * lower[j][k];
                }
                if (i == j) {
                    double diag = matrix[i][i] - sum;
                    if (diag <= 1e-15) {
                        throw new IllegalArgumentException("Matrix is not positive definite at index " + i);
                    }
                    lower[i][j] = Math.sqrt(diag);
                } else {
                    lower[i][j] = (matrix[i][j] - sum) / lower[j][j];
                }
            }
        }
    }

    public double[] solve(double[] b) {
        if (b.length != n) {
            throw new IllegalArgumentException("Vector dimension mismatch");
        }
        double[] y = new double[n];
        for (int i = 0; i < n; i++) {
            double sum = b[i];
            for (int k = 0; k < i; k++) sum -= lower[i][k] * y[k];
            y[i] = sum / lower[i][i];
        }
        double[] x = new double[n];
        for (int i = n - 1; i >= 0; i--) {
            double sum = y[i];
            for (int k = i + 1; k < n; k++) sum -= lower[k][i] * x[k];
            x[i] = sum / lower[i][i];
        }
        return x;
    }

    public double logDeterminant() {
        double ld = 0.0;
        for (int i = 0; i < n; i++) ld += Math.log(lower[i][i]);
        return 2.0 * ld;
    }

    public double[][] inverse() {
        double[][] inv = new double[n][n];
        double[] e = new double[n];
        for (int i = 0; i < n; i++) {
            e[i] = 1.0;
            double[] col = solve(e);
            e[i] = 0.0;
            for (int r = 0; r < n; r++) inv[r][i] = col[r];
        }
        return inv;
    }

    public double[][] lowerFactor() {
        double[][] copy = new double[n][n];
        for (int i = 0; i < n; i++) System.arraycopy(lower[i], 0, copy[i], 0, n);
        return copy;
    }
}
