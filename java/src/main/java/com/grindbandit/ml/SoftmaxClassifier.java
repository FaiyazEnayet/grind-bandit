package com.grindbandit.ml;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;
import com.grindbandit.math.VectorOps;

/**
 * L2-regularized multinomial logistic regression (Softmax classifier) trained via
 * batch gradient descent with momentum.
 */
public final class SoftmaxClassifier {

    private final int numClasses;
    private final int featureDim;
    private final double l2Penalty;
    private final double[][] weights;
    private final double[] biases;

    public SoftmaxClassifier(int numClasses, int featureDim, double l2Penalty) {
        this.numClasses = MathGuards.requireAtLeast(numClasses, 2, "numClasses");
        this.featureDim = MathGuards.requirePositiveInt(featureDim, "featureDim");
        this.l2Penalty = MathGuards.requireNonNegative(l2Penalty, "l2Penalty");
        this.weights = new double[numClasses][featureDim];
        this.biases = new double[numClasses];
    }

    public SoftmaxClassifier fit(double[][] x, int[] y, double learningRate, double momentum, int epochs) {
        MathGuards.requireNonNull(x, "x");
        MathGuards.requireNonNull(y, "y");
        if (x.length == 0 || x.length != y.length) {
            throw new IllegalArgumentException("Invalid training dataset");
        }
        MathGuards.requirePositive(learningRate, "learningRate");
        MathGuards.requireClosedInterval(momentum, 0.0, 0.999, "momentum");
        MathGuards.requirePositiveInt(epochs, "epochs");

        int n = x.length;
        double[][] velW = new double[numClasses][featureDim];
        double[] velB = new double[numClasses];
        double[][] gradW = new double[numClasses][featureDim];
        double[] gradB = new double[numClasses];

        for (int epoch = 0; epoch < epochs; epoch++) {
            for (int c = 0; c < numClasses; c++) {
                java.util.Arrays.fill(gradW[c], 0.0);
                gradB[c] = 0.0;
            }
            for (int i = 0; i < n; i++) {
                double[] probs = predictProba(x[i]);
                for (int c = 0; c < numClasses; c++) {
                    double err = probs[c] - (c == y[i] ? 1.0 : 0.0);
                    gradB[c] += err;
                    for (int j = 0; j < featureDim; j++) {
                        gradW[c][j] += err * x[i][j];
                    }
                }
            }
            double invN = 1.0 / n;
            for (int c = 0; c < numClasses; c++) {
                velB[c] = momentum * velB[c] - learningRate * (gradB[c] * invN);
                biases[c] += velB[c];
                for (int j = 0; j < featureDim; j++) {
                    double g = gradW[c][j] * invN + l2Penalty * weights[c][j];
                    velW[c][j] = momentum * velW[c][j] - learningRate * g;
                    weights[c][j] += velW[c][j];
                }
            }
        }
        return this;
    }

    public double[] predictProba(double[] row) {
        MathGuards.requireMatchingDimension(row, featureDim, "row");
        double[] logits = new double[numClasses];
        for (int c = 0; c < numClasses; c++) {
            logits[c] = VectorOps.dot(weights[c], row) + biases[c];
        }
        return SpecialFunctions.softmax(logits);
    }

    public int predict(double[] row) {
        return VectorOps.argmax(predictProba(row));
    }

    public double accuracy(double[][] x, int[] y) {
        int correct = 0;
        for (int i = 0; i < x.length; i++) {
            if (predict(x[i]) == y[i]) {
                correct++;
            }
        }
        return (double) correct / x.length;
    }
}
