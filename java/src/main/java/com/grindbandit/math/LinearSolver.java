package com.grindbandit.math;

/**
 * Dense linear algebra factorizations and solvers: Cholesky decomposition for
 * symmetric positive-definite matrices, LU decomposition with partial pivoting
 * for general square systems, matrix inversion, determinant, and ridge solves.
 */
public final class LinearSolver {

    private LinearSolver() {
    }

    /**
     * Lower-triangular Cholesky factor {@code L} such that {@code A = L * L^T}.
     * Throws {@link IllegalArgumentException} if {@code A} is not symmetric
     * positive definite.
     */
    public static double[][] cholesky(double[][] a) {
        MatrixOps.requireSquare(a, "a");
        int n = a.length;
        double[][] l = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j <= i; j++) {
                double sum = a[i][j];
                for (int k = 0; k < j; k++) {
                    sum -= l[i][k] * l[j][k];
                }
                if (i == j) {
                    if (!Double.isFinite(sum) || sum <= 0.0) {
                        throw new IllegalArgumentException(
                                "Matrix is not positive definite at index " + i + " (diag=" + sum + ")");
                    }
                    l[i][j] = Math.sqrt(sum);
                } else {
                    l[i][j] = sum / l[j][j];
                }
            }
        }
        return l;
    }

    /**
     * Attempts Cholesky decomposition, returning {@code null} if {@code A} is
     * not strictly positive definite.
     */
    public static double[][] tryCholesky(double[][] a) {
        try {
            return cholesky(a);
        } catch (IllegalArgumentException ex) {
            return null;
        }
    }

    /**
     * Solves {@code L * y = b} for lower-triangular {@code L}.
     */
    public static double[] forwardSolve(double[][] l, double[] b) {
        MatrixOps.requireSquare(l, "l");
        int n = l.length;
        MathGuards.requireMatchingDimension(b, n, "b");
        double[] y = new double[n];
        for (int i = 0; i < n; i++) {
            double sum = b[i];
            for (int k = 0; k < i; k++) {
                sum -= l[i][k] * y[k];
            }
            double diag = l[i][i];
            if (diag == 0.0) {
                throw new IllegalArgumentException("Singular lower-triangular factor at index " + i);
            }
            y[i] = sum / diag;
        }
        return y;
    }

    /**
     * Solves {@code L^T * x = y} for lower-triangular {@code L}.
     */
    public static double[] backSolveTranspose(double[][] l, double[] y) {
        MatrixOps.requireSquare(l, "l");
        int n = l.length;
        MathGuards.requireMatchingDimension(y, n, "y");
        double[] x = new double[n];
        for (int i = n - 1; i >= 0; i--) {
            double sum = y[i];
            for (int k = i + 1; k < n; k++) {
                sum -= l[k][i] * x[k];
            }
            double diag = l[i][i];
            if (diag == 0.0) {
                throw new IllegalArgumentException("Singular upper-triangular factor at index " + i);
            }
            x[i] = sum / diag;
        }
        return x;
    }

    /**
     * Solves SPD system {@code A * x = b} via Cholesky decomposition.
     */
    public static double[] solveSpd(double[][] a, double[] b) {
        double[][] l = cholesky(a);
        return backSolveTranspose(l, forwardSolve(l, b));
    }

    /**
     * Computes {@code d^T * Sigma * d} accurately via Cholesky factor
     * {@code ||L^T d||^2} when positive definite, falling back to the explicit
     * quadratic form otherwise.
     */
    public static double stableQuadraticForm(double[][] sigma, double[] d) {
        double[][] l = tryCholesky(sigma);
        if (l != null) {
            double[] ltd = MatrixOps.transposeMatVec(l, d);
            return VectorOps.norm2Squared(ltd);
        }
        return MatrixOps.quadraticForm(d, sigma, d);
    }

    /**
     * Solves general square linear system {@code A * x = b} using Gaussian
     * elimination with partial pivoting.
     */
    public static double[] solve(double[][] a, double[] b) {
        MatrixOps.requireSquare(a, "a");
        int n = a.length;
        MathGuards.requireMatchingDimension(b, n, "b");
        double[][] lu = MatrixOps.copy(a);
        double[] rhs = VectorOps.copy(b);

        for (int k = 0; k < n; k++) {
            int pivot = k;
            double maxVal = Math.abs(lu[k][k]);
            for (int i = k + 1; i < n; i++) {
                double av = Math.abs(lu[i][k]);
                if (av > maxVal) {
                    maxVal = av;
                    pivot = i;
                }
            }
            if (!Double.isFinite(maxVal) || maxVal <= 1e-15) {
                throw new IllegalArgumentException("Matrix is singular or ill-conditioned at column " + k);
            }
            if (pivot != k) {
                double[] tmpRow = lu[k];
                lu[k] = lu[pivot];
                lu[pivot] = tmpRow;
                double tmpRhs = rhs[k];
                rhs[k] = rhs[pivot];
                rhs[pivot] = tmpRhs;
            }
            double diag = lu[k][k];
            for (int i = k + 1; i < n; i++) {
                double factor = lu[i][k] / diag;
                lu[i][k] = 0.0;
                for (int j = k + 1; j < n; j++) {
                    lu[i][j] -= factor * lu[k][j];
                }
                rhs[i] -= factor * rhs[k];
            }
        }

        double[] x = new double[n];
        for (int i = n - 1; i >= 0; i--) {
            double sum = rhs[i];
            for (int j = i + 1; j < n; j++) {
                sum -= lu[i][j] * x[j];
            }
            x[i] = sum / lu[i][i];
        }
        return x;
    }

    /**
     * Inverts a square matrix using Gauss-Jordan elimination with partial pivoting.
     */
    public static double[][] inverse(double[][] a) {
        MatrixOps.requireSquare(a, "a");
        int n = a.length;
        double[][] aug = new double[n][2 * n];
        for (int i = 0; i < n; i++) {
            System.arraycopy(a[i], 0, aug[i], 0, n);
            aug[i][n + i] = 1.0;
        }
        for (int k = 0; k < n; k++) {
            int pivot = k;
            double maxVal = Math.abs(aug[k][k]);
            for (int i = k + 1; i < n; i++) {
                double av = Math.abs(aug[i][k]);
                if (av > maxVal) {
                    maxVal = av;
                    pivot = i;
                }
            }
            if (!Double.isFinite(maxVal) || maxVal <= 1e-15) {
                throw new IllegalArgumentException("Matrix is singular and cannot be inverted at column " + k);
            }
            if (pivot != k) {
                double[] tmp = aug[k];
                aug[k] = aug[pivot];
                aug[pivot] = tmp;
            }
            double diag = aug[k][k];
            for (int j = 0; j < 2 * n; j++) {
                aug[k][j] /= diag;
            }
            for (int i = 0; i < n; i++) {
                if (i == k) {
                    continue;
                }
                double factor = aug[i][k];
                if (factor != 0.0) {
                    for (int j = 0; j < 2 * n; j++) {
                        aug[i][j] -= factor * aug[k][j];
                    }
                }
            }
        }
        double[][] inv = new double[n][n];
        for (int i = 0; i < n; i++) {
            System.arraycopy(aug[i], n, inv[i], 0, n);
        }
        return inv;
    }

    /**
     * Inverts an SPD matrix via Cholesky factor.
     */
    public static double[][] inverseSpd(double[][] a) {
        double[][] l = cholesky(a);
        int n = l.length;
        double[][] inv = new double[n][n];
        double[] e = new double[n];
        for (int col = 0; col < n; col++) {
            e[col] = 1.0;
            double[] x = backSolveTranspose(l, forwardSolve(l, e));
            for (int row = 0; row < n; row++) {
                inv[row][col] = x[row];
            }
            e[col] = 0.0;
        }
        return MatrixOps.symmetrize(inv);
    }

    /**
     * Computes log determinant of an SPD matrix via Cholesky diagonal sum.
     */
    public static double logDetSpd(double[][] a) {
        double[][] l = cholesky(a);
        double logDet = 0.0;
        for (int i = 0; i < l.length; i++) {
            logDet += Math.log(l[i][i]);
        }
        return 2.0 * logDet;
    }

    /**
     * Solves ridge regression {@code (X^T X + lambda I) w = X^T y}.
     */
    public static double[] solveRidge(double[][] x, double[] y, double lambda) {
        MathGuards.requirePositive(lambda, "lambda");
        MatrixOps.requireRectangular(x, "x");
        if (x.length == 0) {
            throw new IllegalArgumentException("Design matrix X must be non-empty");
        }
        if (x.length != y.length) {
            throw new IllegalArgumentException(
                    "Row count of X (" + x.length + ") must equal length of y (" + y.length + ")");
        }
        int d = x[0].length;
        double[][] xtx = MatrixOps.scaledIdentity(d, lambda);
        double[] xty = new double[d];
        for (int i = 0; i < x.length; i++) {
            double[] row = x[i];
            double yi = y[i];
            for (int j = 0; j < d; j++) {
                double xij = row[j];
                xty[j] += xij * yi;
                for (int k = j; k < d; k++) {
                    xtx[j][k] += xij * row[k];
                }
            }
        }
        for (int j = 0; j < d; j++) {
            for (int k = 0; k < j; k++) {
                xtx[j][k] = xtx[k][j];
            }
        }
        return solveSpd(xtx, xty);
    }
}
