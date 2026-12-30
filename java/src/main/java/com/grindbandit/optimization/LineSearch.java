package com.grindbandit.optimization;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import java.util.function.ToDoubleFunction;

/**
 * 1D line search utilities: Armijo backtracking and golden-section minimization.
 */
public final class LineSearch {

    private LineSearch() {
    }

    public static double armijoBacktracking(
            ToDoubleFunction<double[]> objective,
            double[] x,
            double[] grad,
            double[] direction,
            double initialStep,
            double c1,
            double shrink,
            int maxSteps) {
        MathGuards.requirePositive(initialStep, "initialStep");
        MathGuards.requireOpenInterval(c1, 0.0, 1.0, "c1");
        MathGuards.requireOpenInterval(shrink, 0.0, 1.0, "shrink");
        MathGuards.requirePositiveInt(maxSteps, "maxSteps");

        double fx = objective.applyAsDouble(x);
        double dirDeriv = VectorOps.dot(grad, direction);
        double step = initialStep;
        for (int i = 0; i < maxSteps; i++) {
            double[] trial = VectorOps.axpy(step, direction, x);
            double ft = objective.applyAsDouble(trial);
            if (ft <= fx + c1 * step * dirDeriv) {
                return step;
            }
            step *= shrink;
        }
        return step;
    }

    public static double goldenSectionMin(
            java.util.function.DoubleUnaryOperator fn,
            double a,
            double b,
            double tol,
            int maxIter) {
        MathGuards.requirePositive(tol, "tol");
        MathGuards.requirePositiveInt(maxIter, "maxIter");
        if (a >= b) {
            throw new IllegalArgumentException("a must be < b");
        }
        double phi = (Math.sqrt(5.0) - 1.0) * 0.5;
        double c = b - phi * (b - a);
        double d = a + phi * (b - a);
        double fc = fn.applyAsDouble(c);
        double fd = fn.applyAsDouble(d);
        for (int i = 0; i < maxIter && (b - a) > tol; i++) {
            if (fc < fd) {
                b = d;
                d = c;
                fd = fc;
                c = b - phi * (b - a);
                fc = fn.applyAsDouble(c);
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + phi * (b - a);
                fd = fn.applyAsDouble(d);
            }
        }
        return 0.5 * (a + b);
    }
}
