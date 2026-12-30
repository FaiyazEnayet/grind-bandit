package com.grindbandit.bayesian;

import com.grindbandit.linalg.DenseMatrix;
import com.grindbandit.linalg.DenseVector;

/**
 * Lightweight 1D Gaussian Process regressor with RBF kernel for Bayesian
 * optimization and smooth reward surface modeling.
 */
public final class GaussianProcess1D {

    private final double lengthScale;
    private final double signalVar;
    private final double noiseVar;
    private double[] xTrain = new double[0];
    private DenseMatrix kInv;
    private double[] alpha = new double[0];

    public GaussianProcess1D(double lengthScale, double signalVar, double noiseVar) {
        this.lengthScale = Math.max(1e-4, lengthScale);
        this.signalVar = Math.max(1e-6, signalVar);
        this.noiseVar = Math.max(1e-8, noiseVar);
    }

    public void fit(double[] x, double[] y) {
        int n = x.length;
        this.xTrain = x.clone();
        double[][] kData = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                double val = kernel(x[i], x[j]);
                if (i == j) val += noiseVar;
                kData[i][j] = val;
            }
        }
        this.kInv = DenseMatrix.fromArray(kData).inverse();
        this.alpha = kInv.multiply(DenseVector.wrapCopy(y)).toArray();
    }

    public double[] predict(double xStar) {
        int n = xTrain.length;
        if (n == 0) {
            return new double[]{0.0, signalVar};
        }
        double[] kStar = new double[n];
        for (int i = 0; i < n; i++) {
            kStar[i] = kernel(xStar, xTrain[i]);
        }
        double mean = 0.0;
        for (int i = 0; i < n; i++) {
            mean += kStar[i] * alpha[i];
        }
        double[] v = kInv.multiply(DenseVector.wrapCopy(kStar)).toArray();
        double quad = 0.0;
        for (int i = 0; i < n; i++) {
            quad += kStar[i] * v[i];
        }
        double var = Math.max(0.0, signalVar - quad);
        return new double[]{mean, var};
    }

    private double kernel(double a, double b) {
        double d = (a - b) / lengthScale;
        return signalVar * Math.exp(-0.5 * d * d);
    }
}
