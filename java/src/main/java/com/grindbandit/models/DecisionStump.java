package com.grindbandit.models;

import com.grindbandit.math.MathGuards;

/**
 * Single-split regression decision stump minimizing weighted squared error.
 */
public final class DecisionStump {

    private int splitFeature = -1;
    private double splitThreshold;
    private double leftValue;
    private double rightValue;
    private double mseReduction;
    private boolean fitted;

    public DecisionStump() {
    }

    public DecisionStump fit(double[][] x, double[] y) {
        MathGuards.requireNonNull(x, "x");
        MathGuards.requireNonEmpty(y, "y");
        int n = x.length;
        int d = x[0].length;
        if (n != y.length) {
            throw new IllegalArgumentException("Row count mismatch");
        }
        double totalSum = 0.0;
        double totalSq = 0.0;
        for (double yi : y) {
            totalSum += yi;
            totalSq += yi * yi;
        }
        double totalMean = totalSum / n;
        double totalSse = Math.max(0.0, totalSq - n * totalMean * totalMean);
        double bestSse = totalSse;
        leftValue = totalMean;
        rightValue = totalMean;
        splitFeature = -1;

        for (int f = 0; f < d; f++) {
            Integer[] order = new Integer[n];
            for (int i = 0; i < n; i++) {
                order[i] = i;
            }
            final int col = f;
            java.util.Arrays.sort(order, (i, j) -> Double.compare(x[i][col], x[j][col]));

            double leftSum = 0.0;
            double leftSq = 0.0;
            for (int k = 0; k < n - 1; k++) {
                int idx = order[k];
                double yi = y[idx];
                leftSum += yi;
                leftSq += yi * yi;
                double currX = x[idx][col];
                double nextX = x[order[k + 1]][col];
                if (currX == nextX) {
                    continue;
                }
                int leftN = k + 1;
                int rightN = n - leftN;
                double rightSum = totalSum - leftSum;
                double rightSq = totalSq - leftSq;
                double leftSse = Math.max(0.0, leftSq - (leftSum * leftSum) / leftN);
                double rightSse = Math.max(0.0, rightSq - (rightSum * rightSum) / rightN);
                double sse = leftSse + rightSse;
                if (sse < bestSse) {
                    bestSse = sse;
                    splitFeature = f;
                    splitThreshold = 0.5 * (currX + nextX);
                    leftValue = leftSum / leftN;
                    rightValue = rightSum / rightN;
                }
            }
        }
        this.mseReduction = (totalSse - bestSse) / n;
        this.fitted = true;
        return this;
    }

    public double predictRow(double[] x) {
        ensureFitted();
        if (splitFeature < 0) {
            return leftValue;
        }
        return x[splitFeature] <= splitThreshold ? leftValue : rightValue;
    }

    public double[] predict(double[][] x) {
        ensureFitted();
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = predictRow(x[i]);
        }
        return out;
    }

    public int splitFeature() {
        ensureFitted();
        return splitFeature;
    }

    public double splitThreshold() {
        ensureFitted();
        return splitThreshold;
    }

    public double mseReduction() {
        ensureFitted();
        return mseReduction;
    }

    private void ensureFitted() {
        if (!fitted) {
            throw new IllegalStateException("DecisionStump has not been fitted");
        }
    }
}
