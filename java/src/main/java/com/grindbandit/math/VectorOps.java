package com.grindbandit.math;

import java.util.Arrays;

/**
 * Pure-Java vector operations for small-to-medium dense vectors used in
 * contextual bandit policies, ridge regression, and Adam optimization.
 */
public final class VectorOps {

    private VectorOps() {
    }

    public static double[] zeros(int n) {
        MathGuards.requireAtLeast(n, 0, "n");
        return new double[n];
    }

    public static double[] ones(int n) {
        MathGuards.requireAtLeast(n, 0, "n");
        double[] out = new double[n];
        Arrays.fill(out, 1.0);
        return out;
    }

    public static double[] copy(double[] v) {
        MathGuards.requireNonNull(v, "v");
        return Arrays.copyOf(v, v.length);
    }

    public static double dot(double[] a, double[] b) {
        MathGuards.requireSameLength(a, b, "a", "b");
        double sum = 0.0;
        for (int i = 0; i < a.length; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    /**
     * Kahan-compensated dot product for improved precision on large vectors.
     */
    public static double dotKahan(double[] a, double[] b) {
        MathGuards.requireSameLength(a, b, "a", "b");
        double sum = 0.0;
        double c = 0.0;
        for (int i = 0; i < a.length; i++) {
            double y = (a[i] * b[i]) - c;
            double t = sum + y;
            c = (t - sum) - y;
            sum = t;
        }
        return sum;
    }

    public static double[] add(double[] a, double[] b) {
        MathGuards.requireSameLength(a, b, "a", "b");
        double[] out = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = a[i] + b[i];
        }
        return out;
    }

    public static double[] sub(double[] a, double[] b) {
        MathGuards.requireSameLength(a, b, "a", "b");
        double[] out = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = a[i] - b[i];
        }
        return out;
    }

    public static double[] scale(double[] a, double s) {
        MathGuards.requireNonNull(a, "a");
        double[] out = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = a[i] * s;
        }
        return out;
    }

    public static void addInPlace(double[] target, double[] delta) {
        MathGuards.requireSameLength(target, delta, "target", "delta");
        for (int i = 0; i < target.length; i++) {
            target[i] += delta[i];
        }
    }

    public static void axpyInPlace(double[] y, double a, double[] x) {
        MathGuards.requireSameLength(y, x, "y", "x");
        for (int i = 0; i < y.length; i++) {
            y[i] += a * x[i];
        }
    }

    public static double[] axpy(double a, double[] x, double[] y) {
        MathGuards.requireSameLength(x, y, "x", "y");
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = a * x[i] + y[i];
        }
        return out;
    }

    public static double norm2Squared(double[] v) {
        MathGuards.requireNonNull(v, "v");
        double sum = 0.0;
        for (double x : v) {
            sum += x * x;
        }
        return sum;
    }

    public static double norm2(double[] v) {
        return Math.sqrt(norm2Squared(v));
    }

    public static double normInf(double[] v) {
        MathGuards.requireNonNull(v, "v");
        double max = 0.0;
        for (double x : v) {
            double ax = Math.abs(x);
            if (ax > max) {
                max = ax;
            }
        }
        return max;
    }

    public static double norm1(double[] v) {
        MathGuards.requireNonNull(v, "v");
        double sum = 0.0;
        for (double x : v) {
            sum += Math.abs(x);
        }
        return sum;
    }

    public static double distance2(double[] a, double[] b) {
        MathGuards.requireSameLength(a, b, "a", "b");
        double sum = 0.0;
        for (int i = 0; i < a.length; i++) {
            double d = a[i] - b[i];
            sum += d * d;
        }
        return Math.sqrt(sum);
    }

    public static double sum(double[] v) {
        MathGuards.requireNonNull(v, "v");
        double s = 0.0;
        for (double x : v) {
            s += x;
        }
        return s;
    }

    public static double sumKahan(double[] v) {
        MathGuards.requireNonNull(v, "v");
        double sum = 0.0;
        double c = 0.0;
        for (double x : v) {
            double y = x - c;
            double t = sum + y;
            c = (t - sum) - y;
            sum = t;
        }
        return sum;
    }

    public static double min(double[] v) {
        MathGuards.requireNonEmpty(v, "v");
        double m = v[0];
        for (int i = 1; i < v.length; i++) {
            if (v[i] < m) {
                m = v[i];
            }
        }
        return m;
    }

    public static double max(double[] v) {
        MathGuards.requireNonEmpty(v, "v");
        double m = v[0];
        for (int i = 1; i < v.length; i++) {
            if (v[i] > m) {
                m = v[i];
            }
        }
        return m;
    }

    public static int argmax(double[] v) {
        MathGuards.requireNonEmpty(v, "v");
        int best = 0;
        double bestVal = v[0];
        for (int i = 1; i < v.length; i++) {
            if (v[i] > bestVal) {
                bestVal = v[i];
                best = i;
            }
        }
        return best;
    }

    public static int argmin(double[] v) {
        MathGuards.requireNonEmpty(v, "v");
        int best = 0;
        double bestVal = v[0];
        for (int i = 1; i < v.length; i++) {
            if (v[i] < bestVal) {
                bestVal = v[i];
                best = i;
            }
        }
        return best;
    }

    public static double[][] outer(double[] a, double[] b) {
        MathGuards.requireNonNull(a, "a");
        MathGuards.requireNonNull(b, "b");
        double[][] out = new double[a.length][b.length];
        for (int i = 0; i < a.length; i++) {
            double ai = a[i];
            for (int j = 0; j < b.length; j++) {
                out[i][j] = ai * b[j];
            }
        }
        return out;
    }

    public static double[] normalize(double[] v) {
        double n = norm2(v);
        if (n == 0.0) {
            return zeros(v.length);
        }
        return scale(v, 1.0 / n);
    }

    public static boolean allFinite(double[] v) {
        if (v == null) {
            return false;
        }
        for (double x : v) {
            if (!Double.isFinite(x)) {
                return false;
            }
        }
        return true;
    }

    public static double[] elementwiseMul(double[] a, double[] b) {
        MathGuards.requireSameLength(a, b, "a", "b");
        double[] out = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = a[i] * b[i];
        }
        return out;
    }

    public static double[] elementwiseClamp(double[] v, double lo, double hi) {
        MathGuards.requireNonNull(v, "v");
        double[] out = new double[v.length];
        for (int i = 0; i < v.length; i++) {
            out[i] = MathGuards.clamp(v[i], lo, hi);
        }
        return out;
    }

    public static boolean bitwiseEquals(double[] a, double[] b) {
        if (a.length != b.length) {
            return false;
        }
        for (int i = 0; i < a.length; i++) {
            if (Double.compare(a[i], b[i]) != 0) {
                return false;
            }
        }
        return true;
    }
}
