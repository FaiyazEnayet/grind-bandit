package com.grindbandit.linalg.ext;

import java.util.Random;

/**
 * Dominant eigenpair estimation using deterministic power iteration with
 * Rayleigh quotient convergence tracking.
 */
public final class PowerIteration {

    public static final class EigenPair {
        public final double eigenvalue;
        public final double[] eigenvector;
        public final int iterations;

        public EigenPair(double eigenvalue, double[] eigenvector, int iterations) {
            this.eigenvalue = eigenvalue;
            this.eigenvector = eigenvector;
            this.iterations = iterations;
        }
    }

    private PowerIteration() {}

    public static EigenPair dominant(double[][] matrix, int maxIter, double tol, long seed) {
        int n = matrix.length;
        Random rng = new Random(seed);
        double[] vec = new double[n];
        for (int i = 0; i < n; i++) vec[i] = rng.nextDouble() + 0.1;
        normalize(vec);

        double prevLambda = 0.0;
        double lambda = 0.0;
        int iter = 0;
        for (iter = 1; iter <= maxIter; iter++) {
            double[] next = matVec(matrix, vec);
            double norm = norm(next);
            if (norm <= 1e-18) {
                return new EigenPair(0.0, vec, iter);
            }
            for (int i = 0; i < n; i++) next[i] /= norm;
            double[] ax = matVec(matrix, next);
            lambda = dot(next, ax);
            vec = next;
            if (Math.abs(lambda - prevLambda) <= tol) break;
            prevLambda = lambda;
        }
        return new EigenPair(lambda, vec, iter);
    }

    private static double[] matVec(double[][] m, double[] x) {
        double[] out = new double[m.length];
        for (int i = 0; i < m.length; i++) {
            double s = 0.0;
            for (int j = 0; j < x.length; j++) s += m[i][j] * x[j];
            out[i] = s;
        }
        return out;
    }

    private static double dot(double[] a, double[] b) {
        double s = 0.0;
        for (int i = 0; i < a.length; i++) s += a[i] * b[i];
        return s;
    }

    private static double norm(double[] x) {
        return Math.sqrt(dot(x, x));
    }

    private static void normalize(double[] x) {
        double nrm = norm(x);
        if (nrm > 1e-18) {
            for (int i = 0; i < x.length; i++) x[i] /= nrm;
        }
    }
}
