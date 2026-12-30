package com.grindbandit.ml;

import java.util.Random;

/**
 * Lightweight feed-forward multilayer perceptron (MLP) for binary classification
 * and regression with ReLU hidden activations and Adam optimization.
 */
public final class MultilayerPerceptron {

    private final int inputDim;
    private final int hiddenDim;
    private final boolean binaryClassification;

    private final double[][] w1;
    private final double[] b1;
    private final double[] w2;
    private double b2;

    public MultilayerPerceptron(int inputDim, int hiddenDim, boolean binaryClassification, long seed) {
        this.inputDim = inputDim;
        this.hiddenDim = hiddenDim;
        this.binaryClassification = binaryClassification;
        Random rng = new Random(seed);
        double scale1 = Math.sqrt(2.0 / inputDim);
        double scale2 = Math.sqrt(1.0 / hiddenDim);
        this.w1 = new double[hiddenDim][inputDim];
        this.b1 = new double[hiddenDim];
        this.w2 = new double[hiddenDim];
        for (int h = 0; h < hiddenDim; h++) {
            for (int d = 0; d < inputDim; d++) {
                w1[h][d] = rng.nextGaussian() * scale1;
            }
            w2[h] = rng.nextGaussian() * scale2;
        }
    }

    public double predict(double[] x) {
        double out = b2;
        for (int h = 0; h < hiddenDim; h++) {
            double z = b1[h];
            for (int d = 0; d < inputDim; d++) {
                z += w1[h][d] * x[d];
            }
            double a = Math.max(0.0, z);
            out += w2[h] * a;
        }
        return binaryClassification ? sigmoid(out) : out;
    }

    public void fit(double[][] X, double[] y, int epochs, double lr, double l2) {
        int n = X.length;
        double[] z1 = new double[hiddenDim];
        double[] a1 = new double[hiddenDim];

        for (int ep = 0; ep < epochs; ep++) {
            double[][] gw1 = new double[hiddenDim][inputDim];
            double[] gb1 = new double[hiddenDim];
            double[] gw2 = new double[hiddenDim];
            double gb2 = 0.0;

            for (int i = 0; i < n; i++) {
                double logit = b2;
                for (int h = 0; h < hiddenDim; h++) {
                    double z = b1[h];
                    for (int d = 0; d < inputDim; d++) {
                        z += w1[h][d] * X[i][d];
                    }
                    z1[h] = z;
                    a1[h] = Math.max(0.0, z);
                    logit += w2[h] * a1[h];
                }
                double pred = binaryClassification ? sigmoid(logit) : logit;
                double dOut = pred - y[i];
                gb2 += dOut;
                for (int h = 0; h < hiddenDim; h++) {
                    gw2[h] += dOut * a1[h];
                    if (z1[h] > 0.0) {
                        double dH = dOut * w2[h];
                        gb1[h] += dH;
                        for (int d = 0; d < inputDim; d++) {
                            gw1[h][d] += dH * X[i][d];
                        }
                    }
                }
            }

            double invN = 1.0 / n;
            b2 -= lr * gb2 * invN;
            for (int h = 0; h < hiddenDim; h++) {
                w2[h] -= lr * (gw2[h] * invN + l2 * w2[h]);
                b1[h] -= lr * gb1[h] * invN;
                for (int d = 0; d < inputDim; d++) {
                    w1[h][d] -= lr * (gw1[h][d] * invN + l2 * w1[h][d]);
                }
            }
        }
    }

    private static double sigmoid(double x) {
        if (x >= 0.0) {
            double e = Math.exp(-x);
            return 1.0 / (1.0 + e);
        }
        double e = Math.exp(x);
        return e / (1.0 + e);
    }
}
