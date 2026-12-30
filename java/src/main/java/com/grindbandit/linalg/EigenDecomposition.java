package com.grindbandit.linalg;

import com.grindbandit.math.MatrixOps;
import java.util.Arrays;

/**
 * Symmetric eigendecomposition via Jacobi rotations returning eigenvalues sorted
 * in descending order and corresponding orthonormal eigenvectors as columns.
 */
public final class EigenDecomposition {

    private final double[] eigenvalues;
    private final double[][] eigenvectors;

    public EigenDecomposition(double[][] symmetricMatrix) {
        MatrixOps.requireSquare(symmetricMatrix, "symmetricMatrix");
        int n = symmetricMatrix.length;
        double[][] a = MatrixOps.symmetrize(symmetricMatrix);
        double[][] v = MatrixOps.identity(n);
        int maxSweeps = Math.max(50, n * n * 10);

        for (int sweep = 0; sweep < maxSweeps; sweep++) {
            int p = 0;
            int q = 1;
            double maxOff = 0.0;
            for (int i = 0; i < n; i++) {
                for (int j = i + 1; j < n; j++) {
                    double val = Math.abs(a[i][j]);
                    if (val > maxOff) {
                        maxOff = val;
                        p = i;
                        q = j;
                    }
                }
            }
            if (maxOff < 1e-12) {
                break;
            }
            double app = a[p][p];
            double aqq = a[q][q];
            double apq = a[p][q];
            double tau = (aqq - app) / (2.0 * apq);
            double t = Math.signum(tau >= 0 ? 1.0 : -1.0) / (Math.abs(tau) + Math.hypot(1.0, tau));
            double c = 1.0 / Math.hypot(1.0, t);
            double s = t * c;

            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            for (int k = 0; k < n; k++) {
                if (k != p && k != q) {
                    double akp = a[k][p];
                    double akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[p][k] = a[k][p];
                    a[k][q] = s * akp + c * akq;
                    a[q][k] = a[k][q];
                }
            }
            for (int k = 0; k < n; k++) {
                double vkp = v[k][p];
                double vkq = v[k][q];
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }

        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        double[] rawVals = new double[n];
        for (int i = 0; i < n; i++) {
            rawVals[i] = a[i][i];
        }
        Arrays.sort(order, (i, j) -> Double.compare(rawVals[j], rawVals[i]));

        this.eigenvalues = new double[n];
        this.eigenvectors = new double[n][n];
        for (int col = 0; col < n; col++) {
            int src = order[col];
            eigenvalues[col] = rawVals[src];
            for (int row = 0; row < n; row++) {
                eigenvectors[row][col] = v[row][src];
            }
        }
    }

    public double[] eigenvalues() {
        return eigenvalues.clone();
    }

    public double[][] eigenvectors() {
        return MatrixOps.copy(eigenvectors);
    }

    public double conditionNumber() {
        double max = Math.abs(eigenvalues[0]);
        double min = Math.abs(eigenvalues[eigenvalues.length - 1]);
        if (min <= 1e-15) {
            return Double.POSITIVE_INFINITY;
        }
        return max / min;
    }

    public double[] explainedVarianceRatio() {
        double total = 0.0;
        for (double lam : eigenvalues) {
            total += Math.max(0.0, lam);
        }
        double[] ratio = new double[eigenvalues.length];
        if (total <= 1e-18) {
            return ratio;
        }
        for (int i = 0; i < eigenvalues.length; i++) {
            ratio[i] = Math.max(0.0, eigenvalues[i]) / total;
        }
        return ratio;
    }
}
