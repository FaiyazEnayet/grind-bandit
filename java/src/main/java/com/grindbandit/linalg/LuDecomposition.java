package com.grindbandit.linalg;

import com.grindbandit.math.MathGuards;

/**
 * Partial-pivoting LU decomposition (P * A = L * U) supporting determinants,
 * singularity checks, linear system solves, and matrix inversion.
 */
public final class LuDecomposition {

    private final double[][] lu;
    private final int[] pivot;
    private final int pivotSign;
    private final int n;

    public LuDecomposition(double[][] matrix) {
        MathGuards.requireNonNull(matrix, "matrix");
        this.n = matrix.length;
        if (n == 0 || matrix[0].length != n) {
            throw new IllegalArgumentException("LU decomposition requires a non-empty square matrix");
        }
        this.lu = new double[n][n];
        for (int i = 0; i < n; i++) {
            if (matrix[i].length != n) {
                throw new IllegalArgumentException("Matrix must be square");
            }
            System.arraycopy(matrix[i], 0, this.lu[i], 0, n);
        }
        this.pivot = new int[n];
        for (int i = 0; i < n; i++) {
            pivot[i] = i;
        }
        int sign = 1;
        for (int j = 0; j < n; j++) {
            double[] colJ = new double[n];
            for (int i = 0; i < n; i++) {
                colJ[i] = lu[i][j];
            }
            for (int i = 0; i < n; i++) {
                double[] rowI = lu[i];
                int kMax = Math.min(i, j);
                double s = 0.0;
                for (int k = 0; k < kMax; k++) {
                    s += rowI[k] * colJ[k];
                }
                colJ[i] -= s;
                rowI[j] = colJ[i];
            }
            int p = j;
            for (int i = j + 1; i < n; i++) {
                if (Math.abs(colJ[i]) > Math.abs(colJ[p])) {
                    p = i;
                }
            }
            if (p != j) {
                double[] tmp = lu[p];
                lu[p] = lu[j];
                lu[j] = tmp;
                int t = pivot[p];
                pivot[p] = pivot[j];
                pivot[j] = t;
                sign = -sign;
            }
            if (j < n && lu[j][j] != 0.0) {
                for (int i = j + 1; i < n; i++) {
                    lu[i][j] /= lu[j][j];
                }
            }
        }
        this.pivotSign = sign;
    }

    public boolean isNonSingular() {
        for (int j = 0; j < n; j++) {
            if (Math.abs(lu[j][j]) < 1e-14) {
                return false;
            }
        }
        return true;
    }

    public double determinant() {
        double det = pivotSign;
        for (int j = 0; j < n; j++) {
            det *= lu[j][j];
        }
        return det;
    }

    public double[] solve(double[] b) {
        MathGuards.requireMatchingDimension(b, n, "b");
        if (!isNonSingular()) {
            throw new IllegalStateException("Matrix is singular");
        }
        double[] x = new double[n];
        for (int i = 0; i < n; i++) {
            x[i] = b[pivot[i]];
        }
        for (int k = 0; k < n; k++) {
            for (int i = k + 1; i < n; i++) {
                x[i] -= x[k] * lu[i][k];
            }
        }
        for (int k = n - 1; k >= 0; k--) {
            x[k] /= lu[k][k];
            for (int i = 0; i < k; i++) {
                x[i] -= x[k] * lu[i][k];
            }
        }
        return x;
    }

    public double[][] inverse() {
        double[][] inv = new double[n][n];
        double[] e = new double[n];
        for (int col = 0; col < n; col++) {
            java.util.Arrays.fill(e, 0.0);
            e[col] = 1.0;
            double[] sol = solve(e);
            for (int r = 0; r < n; r++) {
                inv[r][col] = sol[r];
            }
        }
        return inv;
    }

    public double[][] lower() {
        double[][] l = new double[n][n];
        for (int i = 0; i < n; i++) {
            l[i][i] = 1.0;
            for (int j = 0; j < i; j++) {
                l[i][j] = lu[i][j];
            }
        }
        return l;
    }

    public double[][] upper() {
        double[][] u = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = i; j < n; j++) {
                u[i][j] = lu[i][j];
            }
        }
        return u;
    }

    public int[] pivot() {
        return pivot.clone();
    }
}
