package com.grindbandit.linalg;

import com.grindbandit.math.MathGuards;

/**
 * Householder QR decomposition (A = Q * R) for tall or square matrices,
 * supporting least-squares solves and full-rank checks.
 */
public final class QrDecomposition {

    private final double[][] qr;
    private final double[] rDiag;
    private final int m;
    private final int n;

    public QrDecomposition(double[][] matrix) {
        MathGuards.requireNonNull(matrix, "matrix");
        this.m = matrix.length;
        if (m == 0 || matrix[0].length == 0) {
            throw new IllegalArgumentException("Matrix must be non-empty");
        }
        this.n = matrix[0].length;
        if (m < n) {
            throw new IllegalArgumentException("QR decomposition requires rows >= cols");
        }
        this.qr = new double[m][n];
        for (int i = 0; i < m; i++) {
            if (matrix[i].length != n) {
                throw new IllegalArgumentException("Ragged matrix at row " + i);
            }
            System.arraycopy(matrix[i], 0, qr[i], 0, n);
        }
        this.rDiag = new double[n];

        for (int k = 0; k < n; k++) {
            double norm = 0.0;
            for (int i = k; i < m; i++) {
                norm = Math.hypot(norm, qr[i][k]);
            }
            if (norm != 0.0) {
                if (qr[k][k] < 0.0) {
                    norm = -norm;
                }
                for (int i = k; i < m; i++) {
                    qr[i][k] /= norm;
                }
                qr[k][k] += 1.0;
                for (int j = k + 1; j < n; j++) {
                    double s = 0.0;
                    for (int i = k; i < m; i++) {
                        s += qr[i][k] * qr[i][j];
                    }
                    s = -s / qr[k][k];
                    for (int i = k; i < m; i++) {
                        qr[i][j] += s * qr[i][k];
                    }
                }
            }
            rDiag[k] = -norm;
        }
    }

    public boolean isFullRank() {
        for (int j = 0; j < n; j++) {
            if (Math.abs(rDiag[j]) < 1e-12) {
                return false;
            }
        }
        return true;
    }

    public double[][] getR() {
        double[][] r = new double[n][n];
        for (int i = 0; i < n; i++) {
            r[i][i] = rDiag[i];
            for (int j = i + 1; j < n; j++) {
                r[i][j] = qr[i][j];
            }
        }
        return r;
    }

    public double[][] getQ() {
        double[][] q = new double[m][n];
        for (int k = n - 1; k >= 0; k--) {
            for (int i = 0; i < m; i++) {
                q[i][k] = 0.0;
            }
            q[k][k] = 1.0;
            for (int j = k; j < n; j++) {
                if (qr[k][k] != 0.0) {
                    double s = 0.0;
                    for (int i = k; i < m; i++) {
                        s += qr[i][k] * q[i][j];
                    }
                    s = -s / qr[k][k];
                    for (int i = k; i < m; i++) {
                        q[i][j] += s * qr[i][k];
                    }
                }
            }
        }
        return q;
    }

    /**
     * Computes least-squares solution minimizing ||A*x - b||_2.
     */
    public double[] solve(double[] b) {
        MathGuards.requireMatchingDimension(b, m, "b");
        if (!isFullRank()) {
            throw new IllegalStateException("Matrix is rank deficient");
        }
        double[] y = b.clone();
        for (int k = 0; k < n; k++) {
            double s = 0.0;
            for (int i = k; i < m; i++) {
                s += qr[i][k] * y[i];
            }
            s = -s / qr[k][k];
            for (int i = k; i < m; i++) {
                y[i] += s * qr[i][k];
            }
        }
        double[] x = new double[n];
        for (int k = n - 1; k >= 0; k--) {
            y[k] /= rDiag[k];
            x[k] = y[k];
            for (int i = 0; i < k; i++) {
                y[i] -= y[k] * qr[i][k];
            }
        }
        return x;
    }
}
