package com.grindbandit.models;

import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;

/**
 * Kernel Ridge Regression supporting RBF (Gaussian), Linear, and Polynomial kernels.
 */
public final class KernelRidgeModel {

    public enum KernelType {
        RBF,
        LINEAR,
        POLYNOMIAL
    }

    private final KernelType kernelType;
    private final double alpha;
    private final double gamma;
    private final int degree;
    private double[][] trainX;
    private double[] dualWeights;
    private boolean fitted;

    public KernelRidgeModel(KernelType kernelType, double alpha, double gamma, int degree) {
        this.kernelType = MathGuards.requireNonNull(kernelType, "kernelType");
        this.alpha = MathGuards.requirePositive(alpha, "alpha");
        this.gamma = MathGuards.requirePositive(gamma, "gamma");
        this.degree = MathGuards.requirePositiveInt(degree, "degree");
    }

    public KernelRidgeModel fit(double[][] x, double[] y) {
        MathGuards.requireNonNull(x, "x");
        MathGuards.requireNonEmpty(y, "y");
        int n = x.length;
        if (n != y.length) {
            throw new IllegalArgumentException("Row count mismatch");
        }
        this.trainX = new double[n][];
        for (int i = 0; i < n; i++) {
            this.trainX[i] = x[i].clone();
        }
        double[][] gram = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = i; j < n; j++) {
                double k = kernel(trainX[i], trainX[j]);
                gram[i][j] = k;
                gram[j][i] = k;
            }
            gram[i][i] += alpha;
        }
        this.dualWeights = LinearSolver.solveSpd(gram, y);
        this.fitted = true;
        return this;
    }

    public double predictRow(double[] x) {
        if (!fitted) {
            throw new IllegalStateException("KernelRidgeModel has not been fitted");
        }
        double sum = 0.0;
        for (int i = 0; i < trainX.length; i++) {
            sum += dualWeights[i] * kernel(x, trainX[i]);
        }
        return sum;
    }

    public double[] predict(double[][] x) {
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = predictRow(x[i]);
        }
        return out;
    }

    private double kernel(double[] a, double[] b) {
        return switch (kernelType) {
            case LINEAR -> VectorOps.dot(a, b);
            case RBF -> {
                double d = VectorOps.distance2(a, b);
                yield Math.exp(-gamma * d * d);
            }
            case POLYNOMIAL -> Math.pow(gamma * VectorOps.dot(a, b) + 1.0, degree);
        };
    }
}
