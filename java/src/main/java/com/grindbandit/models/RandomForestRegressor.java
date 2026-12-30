package com.grindbandit.models;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.List;

/**
 * Bagged ensemble of CART regression trees with deterministic bootstrap sampling.
 */
public final class RandomForestRegressor {

    private final int numTrees;
    private final int maxDepth;
    private final int minSamplesSplit;
    private final long seed;
    private final List<RegressionTree> trees = new ArrayList<>();
    private boolean fitted;

    public RandomForestRegressor(int numTrees, int maxDepth, int minSamplesSplit, long seed) {
        this.numTrees = MathGuards.requirePositiveInt(numTrees, "numTrees");
        this.maxDepth = MathGuards.requirePositiveInt(maxDepth, "maxDepth");
        this.minSamplesSplit = MathGuards.requireAtLeast(minSamplesSplit, 2, "minSamplesSplit");
        this.seed = seed;
    }

    public RandomForestRegressor fit(double[][] x, double[] y) {
        MathGuards.requireNonNull(x, "x");
        MathGuards.requireNonEmpty(y, "y");
        int n = x.length;
        if (n != y.length) {
            throw new IllegalArgumentException("Row count mismatch");
        }
        trees.clear();
        DeterministicRng rng = new DeterministicRng(seed);
        for (int t = 0; t < numTrees; t++) {
            double[][] bx = new double[n][];
            double[] by = new double[n];
            for (int i = 0; i < n; i++) {
                int idx = rng.nextInt(n);
                bx[i] = x[idx];
                by[i] = y[idx];
            }
            RegressionTree tree = new RegressionTree(maxDepth, minSamplesSplit).fit(bx, by);
            trees.add(tree);
        }
        fitted = true;
        return this;
    }

    public double predictRow(double[] x) {
        if (!fitted) {
            throw new IllegalStateException("RandomForestRegressor has not been fitted");
        }
        double sum = 0.0;
        for (RegressionTree tree : trees) {
            sum += tree.predictRow(x);
        }
        return sum / trees.size();
    }

    public double[] predict(double[][] x) {
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = predictRow(x[i]);
        }
        return out;
    }

    public double predictStdDev(double[] x) {
        if (!fitted) {
            throw new IllegalStateException("RandomForestRegressor has not been fitted");
        }
        double mean = predictRow(x);
        double var = 0.0;
        for (RegressionTree tree : trees) {
            double d = tree.predictRow(x) - mean;
            var += d * d;
        }
        return Math.sqrt(var / Math.max(1, trees.size() - 1));
    }
}
