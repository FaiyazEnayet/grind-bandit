package com.grindbandit.math;

import java.util.Arrays;

/**
 * Dense row-major matrix operations for linear bandit posteriors, ridge
 * regression, and covariance checks.
 */
public final class MatrixOps {

    private MatrixOps() {
    }

    public static double[][] zeros(int rows, int cols) {
        MathGuards.requireAtLeast(rows, 0, "rows");
        MathGuards.requireAtLeast(cols, 0, "cols");
        return new double[rows][cols];
    }

    public static double[][] identity(int n) {
        MathGuards.requireAtLeast(n, 0, "n");
        double[][] out = new double[n][n];
        for (int i = 0; i < n; i++) {
            out[i][i] = 1.0;
        }
        return out;
    }

    public static double[][] scaledIdentity(int n, double scale) {
        MathGuards.requireAtLeast(n, 0, "n");
        double[][] out = new double[n][n];
        for (int i = 0; i < n; i++) {
            out[i][i] = scale;
        }
        return out;
    }

    public static double[][] copy(double[][] m) {
        MathGuards.requireNonNull(m, "m");
        double[][] out = new double[m.length][];
        for (int i = 0; i < m.length; i++) {
            out[i] = Arrays.copyOf(m[i], m[i].length);
        }
        return out;
    }

    public static void requireSquare(double[][] m, String name) {
        MathGuards.requireNonNull(m, name);
        int n = m.length;
        for (int i = 0; i < n; i++) {
            if (m[i] == null || m[i].length != n) {
                throw new IllegalArgumentException(name + " must be square; row " + i + " length mismatch");
            }
        }
    }

    public static void requireRectangular(double[][] m, String name) {
        MathGuards.requireNonNull(m, name);
        if (m.length == 0) {
            return;
        }
        int cols = m[0].length;
        for (int i = 1; i < m.length; i++) {
            if (m[i] == null || m[i].length != cols) {
                throw new IllegalArgumentException(name + " must be rectangular; row " + i + " length mismatch");
            }
        }
    }

    public static double[][] add(double[][] a, double[][] b) {
        requireRectangular(a, "a");
        requireRectangular(b, "b");
        if (a.length != b.length || (a.length > 0 && a[0].length != b[0].length)) {
            throw new IllegalArgumentException("Matrix dimensions must match for addition");
        }
        double[][] out = new double[a.length][a.length == 0 ? 0 : a[0].length];
        for (int i = 0; i < a.length; i++) {
            for (int j = 0; j < a[i].length; j++) {
                out[i][j] = a[i][j] + b[i][j];
            }
        }
        return out;
    }

    public static double[][] sub(double[][] a, double[][] b) {
        requireRectangular(a, "a");
        requireRectangular(b, "b");
        if (a.length != b.length || (a.length > 0 && a[0].length != b[0].length)) {
            throw new IllegalArgumentException("Matrix dimensions must match for subtraction");
        }
        double[][] out = new double[a.length][a.length == 0 ? 0 : a[0].length];
        for (int i = 0; i < a.length; i++) {
            for (int j = 0; j < a[i].length; j++) {
                out[i][j] = a[i][j] - b[i][j];
            }
        }
        return out;
    }

    public static double[][] scale(double[][] m, double s) {
        requireRectangular(m, "m");
        double[][] out = new double[m.length][];
        for (int i = 0; i < m.length; i++) {
            out[i] = VectorOps.scale(m[i], s);
        }
        return out;
    }

    public static double[][] transpose(double[][] m) {
        requireRectangular(m, "m");
        if (m.length == 0) {
            return new double[0][0];
        }
        int rows = m.length;
        int cols = m[0].length;
        double[][] out = new double[cols][rows];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                out[j][i] = m[i][j];
            }
        }
        return out;
    }

    public static double[] matVec(double[][] a, double[] x) {
        requireRectangular(a, "a");
        if (a.length == 0) {
            return new double[0];
        }
        if (a[0].length != x.length) {
            throw new IllegalArgumentException(
                    "Matrix cols (" + a[0].length + ") must equal vector len (" + x.length + ")");
        }
        double[] out = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = VectorOps.dot(a[i], x);
        }
        return out;
    }

    public static double[] transposeMatVec(double[][] a, double[] y) {
        requireRectangular(a, "a");
        if (a.length != y.length) {
            throw new IllegalArgumentException(
                    "Matrix rows (" + a.length + ") must equal vector len (" + y.length + ")");
        }
        if (a.length == 0) {
            return new double[0];
        }
        int cols = a[0].length;
        double[] out = new double[cols];
        for (int i = 0; i < a.length; i++) {
            double yi = y[i];
            double[] row = a[i];
            for (int j = 0; j < cols; j++) {
                out[j] += row[j] * yi;
            }
        }
        return out;
    }

    public static double[][] matMul(double[][] a, double[][] b) {
        requireRectangular(a, "a");
        requireRectangular(b, "b");
        if (a.length == 0 || b.length == 0) {
            return new double[0][0];
        }
        int m = a.length;
        int k = a[0].length;
        if (b.length != k) {
            throw new IllegalArgumentException(
                    "Incompatible shapes for matMul: (" + m + "x" + k + ") * (" + b.length + "x" + b[0].length + ")");
        }
        int n = b[0].length;
        double[][] out = new double[m][n];
        for (int i = 0; i < m; i++) {
            double[] ai = a[i];
            double[] oi = out[i];
            for (int p = 0; p < k; p++) {
                double aip = ai[p];
                double[] bp = b[p];
                for (int j = 0; j < n; j++) {
                    oi[j] += aip * bp[j];
                }
            }
        }
        return out;
    }

    public static double quadraticForm(double[] x, double[][] a, double[] y) {
        requireSquare(a, "a");
        MathGuards.requireMatchingDimension(x, a.length, "x");
        MathGuards.requireMatchingDimension(y, a.length, "y");
        double total = 0.0;
        for (int i = 0; i < a.length; i++) {
            double xi = x[i];
            double rowSum = 0.0;
            for (int j = 0; j < a.length; j++) {
                rowSum += a[i][j] * y[j];
            }
            total += xi * rowSum;
        }
        return total;
    }

    public static void addOuterInPlace(double[][] target, double[] x, double weight) {
        requireSquare(target, "target");
        MathGuards.requireMatchingDimension(x, target.length, "x");
        int n = target.length;
        for (int i = 0; i < n; i++) {
            double wxi = weight * x[i];
            for (int j = 0; j < n; j++) {
                target[i][j] += wxi * x[j];
            }
        }
    }

    public static double[][] symmetrize(double[][] m) {
        requireSquare(m, "m");
        int n = m.length;
        double[][] out = new double[n][n];
        for (int i = 0; i < n; i++) {
            out[i][i] = m[i][i];
            for (int j = i + 1; j < n; j++) {
                double avg = 0.5 * (m[i][j] + m[j][i]);
                out[i][j] = avg;
                out[j][i] = avg;
            }
        }
        return out;
    }

    public static double frobeniusNorm(double[][] m) {
        requireRectangular(m, "m");
        double sum = 0.0;
        for (double[] row : m) {
            for (double v : row) {
                sum += v * v;
            }
        }
        return Math.sqrt(sum);
    }

    public static double maxAbsDiff(double[][] a, double[][] b) {
        requireRectangular(a, "a");
        requireRectangular(b, "b");
        if (a.length != b.length || (a.length > 0 && a[0].length != b[0].length)) {
            throw new IllegalArgumentException("Matrix dimensions must match");
        }
        double max = 0.0;
        for (int i = 0; i < a.length; i++) {
            for (int j = 0; j < a[i].length; j++) {
                double d = Math.abs(a[i][j] - b[i][j]);
                if (d > max) {
                    max = d;
                }
            }
        }
        return max;
    }

    public static boolean isSymmetric(double[][] m, double tol) {
        requireSquare(m, "m");
        for (int i = 0; i < m.length; i++) {
            for (int j = i + 1; j < m.length; j++) {
                if (Math.abs(m[i][j] - m[j][i]) > tol) {
                    return false;
                }
            }
        }
        return true;
    }

    public static double trace(double[][] m) {
        requireSquare(m, "m");
        double s = 0.0;
        for (int i = 0; i < m.length; i++) {
            s += m[i][i];
        }
        return s;
    }

    public static boolean allFinite(double[][] m) {
        if (m == null) {
            return false;
        }
        for (double[] row : m) {
            if (!VectorOps.allFinite(row)) {
                return false;
            }
        }
        return true;
    }
}
