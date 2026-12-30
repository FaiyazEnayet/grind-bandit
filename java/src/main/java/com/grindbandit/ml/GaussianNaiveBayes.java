package com.grindbandit.ml;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;

/**
 * Gaussian Naive Bayes classifier with variance smoothing returning calibrated
 * posterior class probabilities.
 */
public final class GaussianNaiveBayes {

    private final double varSmoothing;
    private int numClasses;
    private int featureDim;
    private double[] logPriors;
    private double[][] means;
    private double[][] variances;
    private boolean fitted;

    public GaussianNaiveBayes(double varSmoothing) {
        this.varSmoothing = MathGuards.requirePositive(varSmoothing, "varSmoothing");
    }

    public GaussianNaiveBayes fit(double[][] x, int[] y, int numClasses) {
        MathGuards.requireNonNull(x, "x");
        MathGuards.requireNonNull(y, "y");
        if (x.length == 0 || x.length != y.length) {
            throw new IllegalArgumentException("Invalid training data");
        }
        this.numClasses = MathGuards.requireAtLeast(numClasses, 2, "numClasses");
        this.featureDim = x[0].length;
        int[] counts = new int[numClasses];
        this.means = new double[numClasses][featureDim];
        this.variances = new double[numClasses][featureDim];
        this.logPriors = new double[numClasses];

        for (int i = 0; i < x.length; i++) {
            int c = y[i];
            if (c < 0 || c >= numClasses) {
                throw new IllegalArgumentException("Class index out of bounds: " + c);
            }
            counts[c]++;
            for (int j = 0; j < featureDim; j++) {
                means[c][j] += x[i][j];
            }
        }
        for (int c = 0; c < numClasses; c++) {
            logPriors[c] = Math.log(Math.max(1e-12, (double) counts[c] / x.length));
            if (counts[c] > 0) {
                for (int j = 0; j < featureDim; j++) {
                    means[c][j] /= counts[c];
                }
            }
        }
        for (int i = 0; i < x.length; i++) {
            int c = y[i];
            for (int j = 0; j < featureDim; j++) {
                double d = x[i][j] - means[c][j];
                variances[c][j] += d * d;
            }
        }
        for (int c = 0; c < numClasses; c++) {
            for (int j = 0; j < featureDim; j++) {
                double v = counts[c] > 1 ? variances[c][j] / (counts[c] - 1) : 1.0;
                variances[c][j] = Math.max(v, varSmoothing);
            }
        }
        this.fitted = true;
        return this;
    }

    public double[] predictProba(double[] row) {
        if (!fitted) {
            throw new IllegalStateException("GaussianNaiveBayes has not been fitted");
        }
        MathGuards.requireMatchingDimension(row, featureDim, "row");
        double[] logPost = new double[numClasses];
        for (int c = 0; c < numClasses; c++) {
            double lp = logPriors[c];
            for (int j = 0; j < featureDim; j++) {
                double var = variances[c][j];
                double d = row[j] - means[c][j];
                lp -= 0.5 * (Math.log(2.0 * Math.PI * var) + (d * d) / var);
            }
            logPost[c] = lp;
        }
        return SpecialFunctions.softmax(logPost);
    }

    public int predict(double[] row) {
        double[] probs = predictProba(row);
        int best = 0;
        for (int c = 1; c < probs.length; c++) {
            if (probs[c] > probs[best]) {
                best = c;
            }
        }
        return best;
    }
}
