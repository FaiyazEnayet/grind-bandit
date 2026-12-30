package com.grindbandit.algebra;

import com.grindbandit.linalg.DenseMatrix;
import com.grindbandit.linalg.DenseVector;

/**
 * Ordinary least-squares univariate polynomial curve fitter returning a
 * Polynomial model with R-squared goodness-of-fit computation.
 */
public final class RunningPolynomialFit {

    private RunningPolynomialFit() {}

    public static Polynomial fit(double[] x, double[] y, int degree, double ridgeLambda) {
        int n = x.length;
        int p = degree + 1;
        double[][] ata = new double[p][p];
        double[] aty = new double[p];
        for (int i = 0; i < n; i++) {
            double[] basis = new double[p];
            basis[0] = 1.0;
            for (int k = 1; k < p; k++) basis[k] = basis[k - 1] * x[i];
            for (int r = 0; r < p; r++) {
                aty[r] += basis[r] * y[i];
                for (int c = 0; c < p; c++) ata[r][c] += basis[r] * basis[c];
            }
        }
        for (int r = 0; r < p; r++) ata[r][r] += ridgeLambda;
        double[] w = DenseMatrix.fromArray(ata).solve(DenseVector.wrapCopy(aty)).toArray();
        return new Polynomial(w);
    }

    public static double rSquared(Polynomial model, double[] x, double[] y) {
        double mean = 0.0;
        for (double v : y) mean += v;
        mean /= Math.max(1, y.length);
        double sse = 0.0, sst = 0.0;
        for (int i = 0; i < x.length; i++) {
            double err = y[i] - model.evaluate(x[i]);
            sse += err * err;
            double dev = y[i] - mean;
            sst += dev * dev;
        }
        return sst > 1e-12 ? 1.0 - sse / sst : 1.0;
    }
}
