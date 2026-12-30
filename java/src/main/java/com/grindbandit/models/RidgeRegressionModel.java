package com.grindbandit.models;

import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;

/**
 * L2-regularized linear regression (Ridge) with optional intercept and sample weighting.
 */
public final class RidgeRegressionModel {

    private final double l2Lambda;
    private final boolean fitIntercept;
    private double[] weights;
    private double intercept;
    private boolean fitted;

    public RidgeRegressionModel(double l2Lambda, boolean fitIntercept) {
        this.l2Lambda = MathGuards.requireNonNegative(l2Lambda, "l2Lambda");
        this.fitIntercept = fitIntercept;
    }

    public RidgeRegressionModel fit(double[][] x, double[] y) {
        double[] w = new double[y.length];
        java.util.Arrays.fill(w, 1.0);
        return fit(x, y, w);
    }

    public RidgeRegressionModel fit(double[][] x, double[] y, double[] sampleWeights) {
        MathGuards.requireNonNull(x, "x");
        MathGuards.requireNonEmpty(y, "y");
        MathGuards.requireSameLength(y, sampleWeights, "y", "sampleWeights");
        int n = x.length;
        if (n != y.length || n == 0 || x[0].length == 0) {
            throw new IllegalArgumentException("Invalid training matrix shape");
        }
        int d = x[0].length;
        int aug = fitIntercept ? d + 1 : d;
        double[][] xtx = new double[aug][aug];
        double[] xty = new double[aug];

        for (int i = 0; i < n; i++) {
            double sw = MathGuards.requireNonNegative(sampleWeights[i], "sampleWeights[" + i + "]");
            double yi = MathGuards.requireFinite(y[i], "y[" + i + "]");
            double[] xi = x[i];
            for (int r = 0; r < d; r++) {
                double sxr = sw * xi[r];
                xty[r] += sxr * yi;
                for (int c = r; c < d; c++) {
                    xtx[r][c] += sxr * xi[c];
                }
                if (fitIntercept) {
                    xtx[r][d] += sxr;
                }
            }
            if (fitIntercept) {
                xtx[d][d] += sw;
                xty[d] += sw * yi;
            }
        }
        for (int r = 0; r < aug; r++) {
            for (int c = 0; c < r; c++) {
                xtx[r][c] = xtx[c][r];
            }
        }
        double reg = Math.max(l2Lambda, 1e-12);
        for (int r = 0; r < d; r++) {
            xtx[r][r] += reg;
        }
        if (fitIntercept) {
            xtx[d][d] += 1e-12;
        }
        double[] sol = LinearSolver.solveSpd(xtx, xty);
        this.weights = new double[d];
        System.arraycopy(sol, 0, this.weights, 0, d);
        this.intercept = fitIntercept ? sol[d] : 0.0;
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
            throw new IllegalStateException("RidgeRegressionModel has not been fitted");
        }
    }
}
