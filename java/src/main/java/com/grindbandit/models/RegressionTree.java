package com.grindbandit.models;

import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * CART-style regression tree minimizing squared error with max-depth and
 * minimum-samples-split stopping rules.
 */
public final class RegressionTree {

    private static final class Node {
        final boolean isLeaf;
        final double value;
        final int feature;
        final double threshold;
        final Node left;
        final Node right;

        Node(double value) {
            this(true, value, -1, 0.0, null, null);
        }

        Node(boolean isLeaf, double value, int feature, double threshold, Node left, Node right) {
            this.isLeaf = isLeaf;
            this.value = value;
            this.feature = feature;
            this.threshold = threshold;
            this.left = left;
            this.right = right;
        }
    }

    private final int maxDepth;
    private final int minSamplesSplit;
    private Node root;
    private boolean fitted;

    public RegressionTree(int maxDepth, int minSamplesSplit) {
        this.maxDepth = MathGuards.requirePositiveInt(maxDepth, "maxDepth");
        this.minSamplesSplit = MathGuards.requireAtLeast(minSamplesSplit, 2, "minSamplesSplit");
    }

    public RegressionTree fit(double[][] x, double[] y) {
        MathGuards.requireNonNull(x, "x");
        MathGuards.requireNonEmpty(y, "y");
        if (x.length != y.length) {
            throw new IllegalArgumentException("Row count mismatch");
        }
        int[] indices = new int[x.length];
        for (int i = 0; i < x.length; i++) {
            indices[i] = i;
        }
        this.root = build(x, y, indices, 0);
        this.fitted = true;
        return this;
    }

    private Node build(double[][] x, double[] y, int[] indices, int depth) {
        double sum = 0.0;
        double sumSq = 0.0;
        for (int idx : indices) {
            sum += y[idx];
            sumSq += y[idx] * y[idx];
        }
        int n = indices.length;
        double mean = sum / n;
        double totalSse = Math.max(0.0, sumSq - n * mean * mean);
        if (depth >= maxDepth || n < minSamplesSplit || totalSse <= 1e-12) {
            return new Node(mean);
        }

        int d = x[0].length;
        int bestFeature = -1;
        double bestThreshold = 0.0;
        double bestSse = totalSse;

        for (int f = 0; f < d; f++) {
            final int col = f;
            Integer[] order = new Integer[n];
            for (int i = 0; i < n; i++) {
                order[i] = indices[i];
            }
            Arrays.sort(order, (i, j) -> Double.compare(x[i][col], x[j][col]));

            double leftSum = 0.0;
            double leftSq = 0.0;
            for (int k = 0; k < n - 1; k++) {
                int idx = order[k];
                double yi = y[idx];
                leftSum += yi;
                leftSq += yi * yi;
                double cx = x[idx][col];
                double nx = x[order[k + 1]][col];
                if (cx == nx) {
                    continue;
                }
                int ln = k + 1;
                int rn = n - ln;
                double rs = sum - leftSum;
                double rsq = sumSq - leftSq;
                double lSse = Math.max(0.0, leftSq - (leftSum * leftSum) / ln);
                double rSse = Math.max(0.0, rsq - (rs * rs) / rn);
                double sse = lSse + rSse;
                if (sse < bestSse) {
                    bestSse = sse;
                    bestFeature = f;
                    bestThreshold = 0.5 * (cx + nx);
                }
            }
        }
        if (bestFeature < 0) {
            return new Node(mean);
        }
        List<Integer> leftList = new ArrayList<>();
        List<Integer> rightList = new ArrayList<>();
        for (int idx : indices) {
            if (x[idx][bestFeature] <= bestThreshold) {
                leftList.add(idx);
            } else {
                rightList.add(idx);
            }
        }
        if (leftList.isEmpty() || rightList.isEmpty()) {
            return new Node(mean);
        }
        Node left = build(x, y, toIntArray(leftList), depth + 1);
        Node right = build(x, y, toIntArray(rightList), depth + 1);
        return new Node(false, mean, bestFeature, bestThreshold, left, right);
    }

    public double predictRow(double[] x) {
        if (!fitted) {
            throw new IllegalStateException("RegressionTree has not been fitted");
        }
        Node curr = root;
        while (!curr.isLeaf) {
            curr = x[curr.feature] <= curr.threshold ? curr.left : curr.right;
        }
        return curr.value;
    }

    public double[] predict(double[][] x) {
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = predictRow(x[i]);
        }
        return out;
    }

    private static int[] toIntArray(List<Integer> list) {
        int[] out = new int[list.size()];
        for (int i = 0; i < list.size(); i++) {
            out[i] = list.get(i);
        }
        return out;
    }
}
