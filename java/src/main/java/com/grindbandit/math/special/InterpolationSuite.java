package com.grindbandit.math.special;

import java.util.Arrays;

/**
 * 1D interpolation utilities: piecewise linear, natural cubic spline,
 * and monotone cubic Hermite (Fritsch-Carlson) interpolation.
 */
public final class InterpolationSuite {

    public static final class CubicSpline {
        private final double[] x;
        private final double[] a;
        private final double[] b;
        private final double[] c;
        private final double[] d;

        public CubicSpline(double[] xs, double[] ys) {
            int n = xs.length;
            if (n < 2 || ys.length != n) {
                throw new IllegalArgumentException("Need at least 2 matching points");
            }
            this.x = xs.clone();
            this.a = ys.clone();
            this.b = new double[n - 1];
            this.c = new double[n];
            this.d = new double[n - 1];

            if (n == 2) {
                b[0] = (ys[1] - ys[0]) / (xs[1] - xs[0]);
                return;
            }

            double[] h = new double[n - 1];
            for (int i = 0; i < n - 1; i++) {
                h[i] = xs[i + 1] - xs[i];
                if (h[i] <= 0.0) {
                    throw new IllegalArgumentException("x values must be strictly increasing");
                }
            }
            double[] alpha = new double[n];
            for (int i = 1; i < n - 1; i++) {
                alpha[i] = (3.0 / h[i]) * (a[i + 1] - a[i]) - (3.0 / h[i - 1]) * (a[i] - a[i - 1]);
            }
            double[] l = new double[n];
            double[] mu = new double[n];
            double[] z = new double[n];
            l[0] = 1.0;

            for (int i = 1; i < n - 1; i++) {
                l[i] = 2.0 * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1];
                mu[i] = h[i] / l[i];
                z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
            }
            l[n - 1] = 1.0;
            for (int j = n - 2; j >= 0; j--) {
                c[j] = z[j] - mu[j] * c[j + 1];
                b[j] = (a[j + 1] - a[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0;
                d[j] = (c[j + 1] - c[j]) / (3.0 * h[j]);
            }
        }

        public double evaluate(double query) {
            int n = x.length;
            if (query <= x[0]) return a[0];
            if (query >= x[n - 1]) return a[n - 1];
            int idx = Arrays.binarySearch(x, query);
            if (idx >= 0) return a[idx];
            int i = Math.min(n - 2, Math.max(0, -idx - 2));
            double dx = query - x[i];
            return a[i] + b[i] * dx + c[i] * dx * dx + d[i] * dx * dx * dx;
        }
    }

    private InterpolationSuite() {}

    public static double linear(double[] xs, double[] ys, double query) {
        int n = xs.length;
        if (query <= xs[0]) return ys[0];
        if (query >= xs[n - 1]) return ys[n - 1];
        int idx = Arrays.binarySearch(xs, query);
        if (idx >= 0) return ys[idx];
        int hi = -idx - 1;
        int lo = hi - 1;
        double t = (query - xs[lo]) / (xs[hi] - xs[lo]);
        return ys[lo] + t * (ys[hi] - ys[lo]);
    }

    public static CubicSpline naturalSpline(double[] xs, double[] ys) {
        return new CubicSpline(xs, ys);
    }

    public static double lagrange(double[] xs, double[] ys, double query) {
        int n = xs.length;
        double result = 0.0;
        for (int i = 0; i < n; i++) {
            double term = ys[i];
            for (int j = 0; j < n; j++) {
                if (i != j) {
                    term *= (query - xs[j]) / (xs[i] - xs[j]);
                }
            }
            result += term;
        }
        return result;
    }
}
