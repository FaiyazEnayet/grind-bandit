package com.grindbandit.optim;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import java.util.Arrays;
import java.util.function.UnaryOperator;

/**
 * Projected gradient descent supporting exact Euclidean projections onto the
 * probability simplex, L2 ball, non-negative orthant, and box constraints.
 */
public final class ProjectedGradientOptimizer {

    public record Result(double[] solution, double value, int iterations, double stepChange) {
    }

    private ProjectedGradientOptimizer() {
    }

    /**
     * Exact O(d log d) Euclidean projection onto the probability simplex
     * {@code {w >= 0, sum_i w_i = 1}} (Duchi et al. 2008).
     */
    public static double[] projectSimplex(double[] v) {
        MathGuards.requireNonEmpty(v, "v");
        int n = v.length;
        double[] u = Arrays.copyOf(v, n);
        Arrays.sort(u);
        // Reverse to descending order.
        for (int i = 0; i < n / 2; i++) {
            double tmp = u[i];
            u[i] = u[n - 1 - i];
            u[n - 1 - i] = tmp;
        }
        double cssv = 0.0;
        int rho = 0;
        for (int i = 0; i < n; i++) {
            cssv += u[i];
            double t = (cssv - 1.0) / (i + 1);
            if (u[i] > t) {
                rho = i + 1;
            }
        }
        double theta = 0.0;
        for (int i = 0; i < rho; i++) {
            theta += u[i];
        }
        theta = (theta - 1.0) / rho;
        double[] out = new double[n];
        for (int i = 0; i < n; i++) {
            out[i] = Math.max(0.0, v[i] - theta);
        }
        return out;
    }

    public static double[] projectL2Ball(double[] v, double radius) {
        MathGuards.requirePositive(radius, "radius");
        double n = VectorOps.norm2(v);
        if (n <= radius) {
            return VectorOps.copy(v);
        }
        return VectorOps.scale(v, radius / n);
    }

    public static double[] projectBox(double[] v, double lower, double upper) {
        if (lower > upper) {
            throw new IllegalArgumentException("lower must be <= upper");
        }
        double[] out = new double[v.length];
        for (int i = 0; i < v.length; i++) {
            out[i] = MathGuards.clamp(v[i], lower, upper);
        }
        return out;
    }

    public static Result minimize(
            ObjectiveFunction fn,
            double[] initial,
            UnaryOperator<double[]> projector,
            double stepSize,
            int maxIterations,
            double tolerance) {
        MathGuards.requireNonNull(fn, "fn");
        MathGuards.requireNonNull(projector, "projector");
        MathGuards.requirePositive(stepSize, "stepSize");
        MathGuards.requirePositiveInt(maxIterations, "maxIterations");
        MathGuards.requirePositive(tolerance, "tolerance");

        double[] x = projector.apply(VectorOps.copy(initial));
        double val = fn.evaluate(x).value();
        double diff = Double.POSITIVE_INFINITY;
        int iter = 0;

        for (; iter < maxIterations; iter++) {
            ObjectiveFunction.ValueAndGrad vg = fn.evaluate(x);
            double[] xNext = projector.apply(VectorOps.axpy(-stepSize, vg.gradient(), x));
            diff = VectorOps.distance2(xNext, x);
            x = xNext;
            val = fn.evaluate(x).value();
            if (diff <= tolerance) {
                iter++;
                break;
            }
        }
        return new Result(x, val, iter, diff);
    }
}
