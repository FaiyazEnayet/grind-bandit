package com.grindbandit.ml;

import java.util.ArrayList;
import java.util.List;

/**
 * Gradient-boosted binary classifier using shallow regression tree stumps
 * trained with binomial deviance (logistic log-loss) gradients.
 */
public final class GradientBoostedClassifier {

    private static final class Stump {
        final int feature;
        final double threshold;
        final double leftLeaf;
        final double rightLeaf;

        Stump(int feature, double threshold, double leftLeaf, double rightLeaf) {
            this.feature = feature;
            this.threshold = threshold;
            this.leftLeaf = leftLeaf;
            this.rightLeaf = rightLeaf;
        }

        double predict(double[] x) {
            return x[feature] <= threshold ? leftLeaf : rightLeaf;
        }
    }

    private final int numEstimators;
    private final double learningRate;
    private double initLogOdds;
    private final List<Stump> stumps = new ArrayList<>();

    public GradientBoostedClassifier(int numEstimators, double learningRate) {
        this.numEstimators = Math.max(1, numEstimators);
        this.learningRate = Math.max(1e-4, learningRate);
    }

    public void fit(double[][] X, int[] y) {
        stumps.clear();
        int n = X.length;
        int d = X[0].length;

        double pos = 0.0;
        for (int yi : y) pos += yi;
        double p0 = Math.max(1e-5, Math.min(1.0 - 1e-5, pos / n));
        this.initLogOdds = Math.log(p0 / (1.0 - p0));

        double[] rawScores = new double[n];
        for (int i = 0; i < n; i++) rawScores[i] = initLogOdds;

        double[] residuals = new double[n];
        double[] hessians = new double[n];

        for (int m = 0; m < numEstimators; m++) {
            for (int i = 0; i < n; i++) {
                double prob = sigmoid(rawScores[i]);
                residuals[i] = y[i] - prob;
                hessians[i] = Math.max(1e-6, prob * (1.0 - prob));
            }
            Stump best = fitBestStump(X, residuals, hessians, d);
            stumps.add(best);
            for (int i = 0; i < n; i++) {
                rawScores[i] += learningRate * best.predict(X[i]);
            }
        }
    }

    public double predictProbability(double[] x) {
        double score = initLogOdds;
        for (Stump s : stumps) {
            score += learningRate * s.predict(x);
        }
        return sigmoid(score);
    }

    public int predictLabel(double[] x, double threshold) {
        return predictProbability(x) >= threshold ? 1 : 0;
    }

    public double[] featureImportances(int numFeatures) {
        double[] counts = new double[numFeatures];
        for (Stump s : stumps) {
            if (s.feature >= 0 && s.feature < numFeatures) {
                counts[s.feature] += 1.0;
            }
        }
        double total = Math.max(1.0, stumps.size());
        for (int i = 0; i < numFeatures; i++) {
            counts[i] /= total;
        }
        return counts;
    }

    private Stump fitBestStump(double[][] X, double[] grad, double[] hess, int numFeatures) {
        int n = X.length;
        int bestFeat = 0;
        double bestThr = 0.0;
        double bestLeft = 0.0;
        double bestRight = 0.0;
        double bestGain = Double.NEGATIVE_INFINITY;

        double totalG = 0.0;
        double totalH = 0.0;
        for (int i = 0; i < n; i++) {
            totalG += grad[i];
            totalH += hess[i];
        }

        for (int f = 0; f < numFeatures; f++) {
            Integer[] order = new Integer[n];
            for (int i = 0; i < n; i++) order[i] = i;
            final int feat = f;
            java.util.Arrays.sort(order, (a, b) -> Double.compare(X[a][feat], X[b][feat]));

            double leftG = 0.0;
            double leftH = 0.0;
            for (int i = 0; i < n - 1; i++) {
                int idx = order[i];
                leftG += grad[idx];
                leftH += hess[idx];
                if (X[order[i + 1]][feat] == X[idx][feat]) {
                    continue;
                }
                double rightG = totalG - leftG;
                double rightH = totalH - leftH;
                double reg = 1.0;
                double gain = (leftG * leftG) / (leftH + reg)
                        + (rightG * rightG) / (rightH + reg)
                        - (totalG * totalG) / (totalH + reg);
                if (gain > bestGain) {
                    bestGain = gain;
                    bestFeat = feat;
                    bestThr = 0.5 * (X[idx][feat] + X[order[i + 1]][feat]);
                    bestLeft = leftG / (leftH + reg);
                    bestRight = rightG / (rightH + reg);
                }
            }
        }
        return new Stump(bestFeat, bestThr, bestLeft, bestRight);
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
