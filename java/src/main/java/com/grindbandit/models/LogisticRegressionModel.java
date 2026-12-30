package com.grindbandit.models;

import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;
import com.grindbandit.math.VectorOps;

/**
 * L2-regularized binary logistic regression trained with Iteratively Reweighted
 * Least Squares (Newton-Raphson) for fast convergence on tabular bandit features.
 */
public final class LogisticRegressionModel {

    private final double l2Lambda;
    private final int maxIter;
    private final double tol;
    private double[] weights;
    private double intercept;
    private boolean fitted;

    public LogisticRegressionModel(double l2Lambda, int maxIter, double tol) {
        this.l2Lambda = MathGuards.requireNonNegative(l2Lambda, "l2Lambda");
        this.maxIter = MathGuards.requirePositiveInt(maxIter, "maxIter");
        this.tol = MathGuards.requirePositive(tol, "tol");
    }

    public LogisticRegressionModel fit(double[][] x, double[] y) {
        MathGuards.requireNonNull(x, "x");
        MathGuards.requireNonEmpty(y, "y");
        int n = x.length;
        if (n != y.length || n == 0 || x[0].length == 0) {
            throw new IllegalArgumentException("Invalid training data shape");
        }
        int d = x[0].length;
        int aug = d + 1;
        double[] beta = new double[aug];
        double[] grad = new double[aug];
        double[][] hess = new double[aug][aug];

        for (int iter = 0; iter < maxIter; iter++) {
            java.util.Arrays.fill(grad, 0.0);
            for (int r = 0; r < aug; r++) {
                java.util.Arrays.fill(hess[r], 0.0);
            }
            for (int i = 0; i < n; i++) {
                double yi = MathGuards.requireBinaryOutcome(y[i], "y[" + i + "]");
                double[] xi = x[i];
                double z = beta[d];
                for (int c = 0; c < d; c++) {
                    z += beta[c] * xi[c];
                }
                double p = SpecialFunctions.sigmoid(z);
                double diff = p - yi;
                double w = Math.max(p * (1.0 - p), 1e-8);
                for (int r = 0; r < d; r++) {
                    grad[r] += diff * xi[r];
                    double wxr = w * xi[r];
                    for (int c = r; c < d; c++) {
                        hess[r][c] += wxr * xi[c];
                    }
                    hess[r][d] += wxr;
                }
                grad[d] += diff;
                hess[d][d] += w;
            }
            for (int r = 0; r < d; r++) {
                grad[r] += l2Lambda * beta[r];
                hess[r][r] += Math.max(l2Lambda, 1e-6);
            }
            hess[d][d] += 1e-6;
            for (int r = 0; r < aug; r++) {
                for (int c = 0; c < r; c++) {
                    hess[r][c] = hess[c][r];
                }
            }
            double[] step = LinearSolver.solveSpd(hess, grad);
            double maxStep = 0.0;
            for (int j = 0; j < aug; j++) {
                beta[j] -= step[j];
                maxStep = Math.max(maxStep, Math.abs(step[j]));
            }
            if (maxStep < tol) {
                break;
            }
        }
        this.weights = new double[d];
        System.arraycopy(beta, 0, this.weights, 0, d);
        this.intercept = beta[d];
        this.fitted = true;
        return this;
    }

    public double predictProba(double[] x) {
        ensureFitted();
        MathGuards.requireMatchingDimension(x, weights.length, "x");
        return SpecialFunctions.sigmoid(VectorOps.dot(weights, x) + intercept);
    }

    public double[] predictProba(double[][] x) {
        ensureFitted();
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = predictProba(x[i]);
        }
        return out;
    }

    public double[] weights() {
        ensureFitted();
        return weights.clone();
    }

    public double intercept() {
        ensureFitted();
        return intercept;
    }

    private void ensureFitted() {
        if (!fitted) {
            throw new IllegalStateException("LogisticRegressionModel has not been fitted");
        }
    }
}
