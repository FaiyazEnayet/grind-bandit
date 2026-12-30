package com.grindbandit.math.special;

import java.util.function.DoubleUnaryOperator;

/**
 * Scalar root-finding algorithms: bisection, secant method, and safeguarded
 * Newton-Raphson for calibrating temperature scalers and dual multipliers.
 */
public final class RootFinders {

    private RootFinders() {}

    public static double bisection(DoubleUnaryOperator fn, double a, double b, double tol, int maxIter) {
        double fa = fn.applyAsDouble(a);
        double fb = fn.applyAsDouble(b);
        if (fa * fb > 0.0) {
            throw new IllegalArgumentException("Root is not bracketed in [" + a + ", " + b + "]");
        }
        double lo = a;
        double hi = b;
        double mid = 0.5 * (lo + hi);
        for (int i = 0; i < maxIter; i++) {
            mid = 0.5 * (lo + hi);
            double fm = fn.applyAsDouble(mid);
            if (Math.abs(fm) <= tol || 0.5 * (hi - lo) <= tol) {
                return mid;
            }
            if (fa * fm <= 0.0) {
                hi = mid;
                fb = fm;
            } else {
                lo = mid;
                fa = fm;
            }
        }
        return mid;
    }

    public static double secant(DoubleUnaryOperator fn, double x0, double x1, double tol, int maxIter) {
        double a = x0;
        double b = x1;
        double fa = fn.applyAsDouble(a);
        double fb = fn.applyAsDouble(b);
        for (int i = 0; i < maxIter; i++) {
            if (Math.abs(fb - fa) < 1e-15) {
                break;
            }
            double next = b - fb * (b - a) / (fb - fa);
            if (Math.abs(next - b) <= tol) {
                return next;
            }
            a = b;
            fa = fb;
            b = next;
            fb = fn.applyAsDouble(b);
        }
        return b;
    }

    public static double newton(
            DoubleUnaryOperator fn, DoubleUnaryOperator dfn, double initial, double tol, int maxIter) {
        double x = initial;
        for (int i = 0; i < maxIter; i++) {
            double fx = fn.applyAsDouble(x);
            if (Math.abs(fx) <= tol) {
                return x;
            }
            double dfx = dfn.applyAsDouble(x);
            if (Math.abs(dfx) < 1e-14) {
                break;
            }
            double next = x - fx / dfx;
            if (Math.abs(next - x) <= tol) {
                return next;
            }
            x = next;
        }
        return x;
    }
}
