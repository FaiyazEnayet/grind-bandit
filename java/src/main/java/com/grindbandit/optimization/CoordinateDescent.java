package com.grindbandit.optimization;

import java.util.function.ToDoubleFunction;

/**
 * Derivative-free coordinate descent optimizer with adaptive per-coordinate
 * step-size shrinkage for low-dimensional hyperparameter tuning.
 */
public final class CoordinateDescent {

    public static final class Result {
        public final double[] params;
        public final double value;
        public final int iterations;

        public Result(double[] params, double value, int iterations) {
            this.params = params.clone();
            this.value = value;
            this.iterations = iterations;
        }
    }

    private CoordinateDescent() {}

    public static Result minimize(
            ToDoubleFunction<double[]> objective,
            double[] initial,
            double[] lower,
            double[] upper,
            double initialStep,
            double tolerance,
            int maxIterations) {
        int dim = initial.length;
        double[] x = initial.clone();
        double[] step = new double[dim];
        for (int i = 0; i < dim; i++) {
            step[i] = initialStep * (upper[i] - lower[i]);
        }
        double bestVal = objective.applyAsDouble(x);

        int iter = 0;
        for (; iter < maxIterations; iter++) {
            boolean improvedAny = false;
            double maxStep = 0.0;
            for (int i = 0; i < dim; i++) {
                if (step[i] > maxStep) maxStep = step[i];
                double orig = x[i];
                double plus = Math.min(upper[i], orig + step[i]);
                x[i] = plus;
                double vPlus = objective.applyAsDouble(x);
                if (vPlus < bestVal) {
                    bestVal = vPlus;
                    improvedAny = true;
                    continue;
                }
                double minus = Math.max(lower[i], orig - step[i]);
                x[i] = minus;
                double vMinus = objective.applyAsDouble(x);
                if (vMinus < bestVal) {
                    bestVal = vMinus;
                    improvedAny = true;
                } else {
                    x[i] = orig;
                    step[i] *= 0.5;
                }
            }
            if (!improvedAny && maxStep < tolerance) {
                break;
            }
        }
        return new Result(x, bestVal, iter);
    }
}
