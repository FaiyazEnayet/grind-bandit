package com.grindbandit.optimization;

/**
 * Two-variable / standard-form Simplex LP solver maximizing c^T x
 * subject to A x <= b, x >= 0 (with non-negative right-hand side b >= 0).
 */
public final class SimplexLpSolver {

    public static final class LpSolution {
        public final double[] primal;
        public final double objectiveValue;
        public final boolean optimal;
        public final boolean unbounded;
        public final int iterations;

        public LpSolution(
                double[] primal, double objectiveValue, boolean optimal, boolean unbounded, int iterations) {
            this.primal = primal;
            this.objectiveValue = objectiveValue;
            this.optimal = optimal;
            this.unbounded = unbounded;
            this.iterations = iterations;
        }
    }

    private SimplexLpSolver() {}

    public static LpSolution maximize(double[][] A, double[] b, double[] c, int maxIterations) {
        int m = A.length;
        int n = c.length;
        if (b.length != m) {
            throw new IllegalArgumentException("Constraint row counts must match");
        }
        int cols = n + m + 1;
        double[][] tableau = new double[m + 1][cols];
        int[] basis = new int[m];

        for (int i = 0; i < m; i++) {
            System.arraycopy(A[i], 0, tableau[i], 0, n);
            tableau[i][n + i] = 1.0;
            tableau[i][cols - 1] = b[i];
            basis[i] = n + i;
        }
        for (int j = 0; j < n; j++) {
            tableau[m][j] = -c[j];
        }

        int iter = 0;
        boolean optimal = false;
        boolean unbounded = false;

        for (; iter < maxIterations; iter++) {
            int enter = -1;
            double mostNeg = -1e-9;
            for (int j = 0; j < cols - 1; j++) {
                if (tableau[m][j] < mostNeg) {
                    mostNeg = tableau[m][j];
                    enter = j;
                }
            }
            if (enter < 0) {
                optimal = true;
                break;
            }

            int leave = -1;
            double bestRatio = Double.POSITIVE_INFINITY;
            for (int i = 0; i < m; i++) {
                double coeff = tableau[i][enter];
                if (coeff > 1e-12) {
                    double ratio = tableau[i][cols - 1] / coeff;
                    if (ratio < bestRatio) {
                        bestRatio = ratio;
                        leave = i;
                    }
                }
            }
            if (leave < 0) {
                unbounded = true;
                break;
            }

            double pivot = tableau[leave][enter];
            for (int j = 0; j < cols; j++) {
                tableau[leave][j] /= pivot;
            }
            for (int i = 0; i <= m; i++) {
                if (i == leave) continue;
                double factor = tableau[i][enter];
                if (Math.abs(factor) > 1e-15) {
                    for (int j = 0; j < cols; j++) {
                        tableau[i][j] -= factor * tableau[leave][j];
                    }
                }
            }
            basis[leave] = enter;
        }

        double[] primal = new double[n];
        for (int i = 0; i < m; i++) {
            if (basis[i] < n) {
                primal[basis[i]] = tableau[i][cols - 1];
            }
        }
        return new LpSolution(primal, tableau[m][cols - 1], optimal, unbounded, iter);
    }
}
