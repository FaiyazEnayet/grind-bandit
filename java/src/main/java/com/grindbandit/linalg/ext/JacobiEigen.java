package com.grindbandit.linalg.ext;

import java.util.Arrays;

/**
 * Symmetric eigendecomposition via classical Jacobi rotations with sorted
 * eigenvalues (descending) and orthonormal eigenvector columns.
 */
public final class JacobiEigen {

    public static final class Result {
        public final double[] eigenvalues;
        public final double[][] eigenvectors;
        public final int iterations;

        public Result(double[] eigenvalues, double[][] eigenvectors, int iterations) {
            this.eigenvalues = eigenvalues;
            this.eigenvectors = eigenvectors;
            this.iterations = iterations;
        }
    }

    private JacobiEigen() {}

    public static Result decompose(double[][] symmetric, double tol, int maxSweeps) {
        int n = symmetric.length;
        double[][] a = new double[n][n];
        double[][] v = new double[n][n];
        for (int i = 0; i < n; i++) {
            System.arraycopy(symmetric[i], 0, a[i], 0, n);
            v[i][i] = 1.0;
        }

        int iter = 0;
        for (int sweep = 0; sweep < maxSweeps; sweep++) {
            iter++;
            double maxOff = 0.0;
            int p = 0;
            int q = 1;
            for (int i = 0; i < n; i++) {
                for (int j = i + 1; j < n; j++) {
                    double absVal = Math.abs(a[i][j]);
                    if (absVal > maxOff) {
                        maxOff = absVal;
                        p = i;
                        q = j;
                    }
                }
            }
            if (maxOff <= tol) break;

            double app = a[p][p];
            double aqq = a[q][q];
            double apq = a[p][q];
            double phi = 0.5 * Math.atan2(2.0 * apq, aqq - app);
            double c = Math.cos(phi);
            double s = Math.sin(phi);

            for (int i = 0; i < n; i++) {
                if (i == p || i == q) continue;
                double aip = a[i][p];
                double aiq = a[i][q];
                a[i][p] = a[p][i] = c * aip - s * aiq;
                a[i][q] = a[q][i] = s * aip + c * aiq;
            }
            a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
            a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
            a[p][q] = a[q][p] = 0.0;

            for (int i = 0; i < n; i++) {
                double vip = v[i][p];
                double viq = v[i][q];
                v[i][p] = c * vip - s * viq;
                v[i][q] = s * vip + c * viq;
            }
        }

        Integer[] order = new Integer[n];
        double[] evals = new double[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
            evals[i] = a[i][i];
        }
        Arrays.sort(order, (i, j) -> Double.compare(evals[j], evals[i]));

        double[] sortedVals = new double[n];
        double[][] sortedVecs = new double[n][n];
        for (int col = 0; col < n; col++) {
            int src = order[col];
            sortedVals[col] = evals[src];
            for (int r = 0; r < n; r++) {
                sortedVecs[r][col] = v[r][src];
            }
        }
        return new Result(sortedVals, sortedVecs, iter);
    }
}
