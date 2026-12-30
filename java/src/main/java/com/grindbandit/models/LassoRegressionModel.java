package com.grindbandit.models;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;

/**
 * L1-regularized linear regression (Lasso) solved via cyclical coordinate descent
 * with soft thresholding.
 */
public final class LassoRegressionModel {

    private final double l1Alpha;
    private final int maxIter;
    private final double tol;
    private double[] weights;
    private double intercept;
    private boolean fitted;

    public LassoRegressionModel(double l1Alpha, int maxIter, double tol) {
        this.l1Alpha = MathGuards.requireNonNegative(l1Alpha, "l1Alpha");
        this.maxIter = MathGuards.requirePositiveInt(maxIter, "maxIter");
        this.tol = MathGuards.requirePositive(tol, "tol");
    }

    public LassoRegressionModel fit(double[][] x, double[] y) {
        MathGuards.requireNonNull(x, "x");
        MathGuards.requireNonEmpty(y, "y");
        int n = x.length;
        int d = x[0].length;
        if (n != y.length) {
            throw new IllegalArgumentException("Row count mismatch");
        }

        double yMean = DescriptiveStats.mean(y);
        double[] xMeans = new double[d];
        for (int j = 0; j < d; j++) {
            double s = 0.0;
            for (int i = 0; i < n; i++) {
                s += x[i][j];
            }
            xMeans[j] = s / n;
        }
        double[][] xc = new double[n][d];
        double[] yc = new double[n];
        double[] colNormSq = new double[d];
        for (int i = 0; i < n; i++) {
            yc[i] = y[i] - yMean;
            for (int j = 0; j < d; j++) {
                double val = x[i][j] - xMeans[j];
                xc[i][j] = val;
                colNormSq[j] += val * val;
            }
        }

        double[] w = new double[d];
        double[] residual = yc.clone();
        double threshold = n * l1Alpha;

        for (int iter = 0; iter < maxIter; iter++) {
            double maxChange = 0.0;
            for (int j = 0; j < d; j++) {
                if (colNormSq[j] <= 1e-12) {
                    continue;
                }
                double oldWj = w[j];
                double rho = 0.0;
                for (int i = 0; i < n; i++) {
                    rho += xc[i][j] * (residual[i] + oldWj * xc[i][j]);
                }
                double newWj = softThreshold(rho, threshold) / colNormSq[j];
                double delta = newWj - oldWj;
                if (delta != 0.0) {
                    for (int i = 0; i < n; i++) {
                        residual[i] -= delta * xc[i][j];
                    }
                    w[j] = newWj;
                    maxChange = Math.max(maxChange, Math.abs(delta));
                }
            }
            if (maxChange < tol) {
                break;
            }
        }
        this.weights = w;
        this.intercept = yMean - VectorOps.dot(w, xMeans);
        this.fitted = true;
        return this;
    }

    public double predictRow(double[] x) {
        ensureFitted();
        MathGuards.requireMatchingDimension(x, weights.length, "x");
        return VectorOps.dot(weights, x) + intercept;
    }

    public double[] predict(double[][] x) {
        ensureFitted();
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = predictRow(x[i]);
        }
        return out;
    }

    public int nonZeroCount() {
        ensureFitted();
        int count = 0;
        for (double w : weights) {
            if (Math.abs(w) > 1e-12) {
                count++;
            }
        }
        return count;
    }

    public double[] weights() {
        ensureFitted();
        return weights.clone();
    }

    public double intercept() {
        ensureFitted();
        return intercept;
    }

    private static double softThreshold(double z, double gamma) {
        if (z > gamma) {
            return z - gamma;
        }
        if (z < -gamma) {
            return z + gamma;
        }
        return 0.0;
    }

    private void ensureFitted() {
        if (!fitted) {
            throw new IllegalStateException("LassoRegressionModel has not been fitted");
        }
    }
}
