package com.grindbandit.models;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.List;

/**
 * Gradient-boosted regression trees minimizing squared error loss.
 */
public final class GradientBoostedRegressor {

    private final int numEstimators;
    private final double learningRate;
    private final int maxDepth;
    private final int minSamplesSplit;
    private double initialPrediction;
    private final List<RegressionTree> stages = new ArrayList<>();
    private boolean fitted;

    public GradientBoostedRegressor(int numEstimators, double learningRate, int maxDepth, int minSamplesSplit) {
        this.numEstimators = MathGuards.requirePositiveInt(numEstimators, "numEstimators");
        this.learningRate = MathGuards.requirePositive(learningRate, "learningRate");
        this.maxDepth = MathGuards.requirePositiveInt(maxDepth, "maxDepth");
        this.minSamplesSplit = MathGuards.requireAtLeast(minSamplesSplit, 2, "minSamplesSplit");
    }

    public GradientBoostedRegressor fit(double[][] x, double[] y) {
        MathGuards.requireNonNull(x, "x");
        MathGuards.requireNonEmpty(y, "y");
        int n = x.length;
        if (n != y.length) {
            throw new IllegalArgumentException("Row count mismatch");
        }
        this.initialPrediction = DescriptiveStats.mean(y);
        double[] preds = new double[n];
        java.util.Arrays.fill(preds, initialPrediction);
        double[] residuals = new double[n];
        stages.clear();

        for (int m = 0; m < numEstimators; m++) {
            for (int i = 0; i < n; i++) {
                residuals[i] = y[i] - preds[i];
            }
            RegressionTree tree = new RegressionTree(maxDepth, minSamplesSplit).fit(x, residuals);
            stages.add(tree);
            for (int i = 0; i < n; i++) {
                preds[i] += learningRate * tree.predictRow(x[i]);
            }
        }
        this.fitted = true;
        return this;
    }

    public double predictRow(double[] x) {
        if (!fitted) {
            throw new IllegalStateException("GradientBoostedRegressor has not been fitted");
        }
        double pred = initialPrediction;
        for (RegressionTree tree : stages) {
            pred += learningRate * tree.predictRow(x);
        }
        return pred;
    }

    public double[] predict(double[][] x) {
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = predictRow(x[i]);
        }
        return out;
    }

    public int stageCount() {
        return stages.size();
    }
}
