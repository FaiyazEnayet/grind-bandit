package com.grindbandit.ope;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;
import com.grindbandit.math.VectorOps;

/**
 * L2-regularized multinomial logistic propensity model trained via batch gradient
 * descent for estimating logging probabilities when propensities are missing.
 */
public final class PropensityModel {

    private final int numActions;
    private final int featureDim;
    private final double l2Penalty;
    private double[][] weights; // [numActions][featureDim]
    private double[] bias;      // [numActions]

    public PropensityModel(int numActions, int featureDim, double l2Penalty) {
        this.numActions = MathGuards.requireAtLeast(numActions, 2, "numActions");
        this.featureDim = MathGuards.requirePositiveInt(featureDim, "featureDim");
        this.l2Penalty = MathGuards.requireNonNegative(l2Penalty, "l2Penalty");
        this.weights = new double[numActions][featureDim];
        this.bias = new double[numActions];
    }

    public PropensityModel fit(double[][] contexts, int[] actions, double learningRate, int epochs) {
        MathGuards.requireNonNull(contexts, "contexts");
        MathGuards.requireNonNull(actions, "actions");
        if (contexts.length == 0 || contexts.length != actions.length) {
            throw new IllegalArgumentException("contexts and actions must be non-empty and same length");
        }
        MathGuards.requirePositive(learningRate, "learningRate");
        MathGuards.requirePositiveInt(epochs, "epochs");
        int n = contexts.length;

        double[][] gradW = new double[numActions][featureDim];
        double[] gradB = new double[numActions];

        for (int epoch = 0; epoch < epochs; epoch++) {
            for (int a = 0; a < numActions; a++) {
                java.util.Arrays.fill(gradW[a], 0.0);
                gradB[a] = 0.0;
            }
            for (int i = 0; i < n; i++) {
                double[] x = contexts[i];
                int y = actions[i];
                if (y < 0 || y >= numActions) {
                    throw new IllegalArgumentException("Action index out of range: " + y);
                }
                double[] probs = predictProbabilities(x);
                for (int a = 0; a < numActions; a++) {
                    double err = probs[a] - (a == y ? 1.0 : 0.0);
                    gradB[a] += err;
                    for (int d = 0; d < featureDim; d++) {
                        gradW[a][d] += err * x[d];
                    }
                }
            }
            double invN = 1.0 / n;
            for (int a = 0; a < numActions; a++) {
                bias[a] -= learningRate * (gradB[a] * invN);
                for (int d = 0; d < featureDim; d++) {
                    double g = gradW[a][d] * invN + l2Penalty * weights[a][d];
                    weights[a][d] -= learningRate * g;
                }
            }
        }
        return this;
    }

    public double[] predictProbabilities(double[] context) {
        MathGuards.requireMatchingDimension(context, featureDim, "context");
        double[] logits = new double[numActions];
        for (int a = 0; a < numActions; a++) {
            logits[a] = VectorOps.dot(weights[a], context) + bias[a];
        }
        return SpecialFunctions.softmax(logits);
    }

    public double propensity(double[] context, int action, double floor) {
        MathGuards.requireOpenInterval(floor, 0.0, 1.0, "floor");
        if (action < 0 || action >= numActions) {
            throw new IllegalArgumentException("Action index out of range: " + action);
        }
        return Math.max(floor, predictProbabilities(context)[action]);
    }

    public double crossEntropyLoss(double[][] contexts, int[] actions) {
        int n = contexts.length;
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            double p = Math.max(1e-12, predictProbabilities(contexts[i])[actions[i]]);
            sum -= Math.log(p);
        }
        return sum / n;
    }

    public int numActions() {
        return numActions;
    }

    public int featureDim() {
        return featureDim;
    }
}
