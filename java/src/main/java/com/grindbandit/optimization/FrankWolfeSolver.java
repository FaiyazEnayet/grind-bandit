package com.grindbandit.optimization;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import java.util.function.Function;
import java.util.function.ToDoubleFunction;

/**
 * Conditional Gradient (Frank-Wolfe) optimizer over the probability simplex
 * for sparse policy mixture learning and convex allocation problems.
 */
public final class FrankWolfeSolver {

    public record Solution(double[] x, double objectiveValue, double dualityGap, int iterations) {
    }

    private FrankWolfeSolver() {
    }

    public static Solution minimizeOnSimplex(
            ToDoubleFunction<double[]> objective,
            Function<double[], double[]> gradient,
            int dim,
            int maxIter,
            double gapTolerance) {
        MathGuards.requirePositiveInt(dim, "dim");
        MathGuards.requirePositiveInt(maxIter, "maxIter");
        MathGuards.requirePositive(gapTolerance, "gapTolerance");

        double[] x = new double[dim];
        java.util.Arrays.fill(x, 1.0 / dim);
        double lastGap = Double.POSITIVE_INFINITY;
        int iter = 0;

        for (int t = 0; t < maxIter; t++) {
            iter = t + 1;
            double[] g = gradient.apply(x);
            int bestIdx = VectorOps.argmin(g);
            double gap = VectorOps.dot(g, x) - g[bestIdx];
            lastGap = Math.max(0.0, gap);
            if (lastGap <= gapTolerance) {
                break;
            }
            double gamma = 2.0 / (t + 2.0);
            for (int i = 0; i < dim; i++) {
                double vertex = i == bestIdx ? 1.0 : 0.0;
                x[i] = (1.0 - gamma) * x[i] + gamma * vertex;
            }
        }
        return new Solution(x, objective.applyAsDouble(x), lastGap, iter);
    }
}
