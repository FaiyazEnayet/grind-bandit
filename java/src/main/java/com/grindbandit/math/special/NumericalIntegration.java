package com.grindbandit.math.special;

import java.util.function.DoubleUnaryOperator;

/**
 * Deterministic 1D numerical quadrature routines: composite Simpson's rule,
 * trapezoidal rule, and Gauss-Legendre 5-point integration.
 */
public final class NumericalIntegration {

    private static final double[] GL5_NODES = {
            -0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640
    };
    private static final double[] GL5_WEIGHTS = {
            0.2369268850561891, 0.4786286704993665, 0.5688888888888889,
            0.4786286704993665, 0.2369268850561891
    };

    private NumericalIntegration() {}

    public static double trapezoid(DoubleUnaryOperator fn, double a, double b, int n) {
        int steps = Math.max(1, n);
        double h = (b - a) / steps;
        double sum = 0.5 * (fn.applyAsDouble(a) + fn.applyAsDouble(b));
        for (int i = 1; i < steps; i++) {
            sum += fn.applyAsDouble(a + i * h);
        }
        return sum * h;
    }

    public static double simpson(DoubleUnaryOperator fn, double a, double b, int n) {
        int steps = Math.max(2, n % 2 == 0 ? n : n + 1);
        double h = (b - a) / steps;
        double sum = fn.applyAsDouble(a) + fn.applyAsDouble(b);
        for (int i = 1; i < steps; i++) {
            double x = a + i * h;
            sum += (i % 2 == 0 ? 2.0 : 4.0) * fn.applyAsDouble(x);
        }
        return sum * (h / 3.0);
    }

    public static double gaussLegendre5(DoubleUnaryOperator fn, double a, double b, int panels) {
        int p = Math.max(1, panels);
        double panelWidth = (b - a) / p;
        double total = 0.0;
        for (int k = 0; k < p; k++) {
            double lo = a + k * panelWidth;
            double mid = lo + 0.5 * panelWidth;
            double half = 0.5 * panelWidth;
            double s = 0.0;
            for (int i = 0; i < 5; i++) {
                s += GL5_WEIGHTS[i] * fn.applyAsDouble(mid + half * GL5_NODES[i]);
            }
            total += half * s;
        }
        return total;
    }
}
