package com.grindbandit.ml;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Isolation Forest anomaly detector using ensembles of random axis-aligned
 * isolation trees to score outlier likelihood in [0, 1].
 */
public final class IsolationForest {

    private static final class IsoNode {
        final int splitFeature;
        final double splitValue;
        final IsoNode left;
        final IsoNode right;
        final int size;

        IsoNode(int size) {
            this.splitFeature = -1;
            this.splitValue = 0.0;
            this.left = null;
            this.right = null;
            this.size = size;
        }

        IsoNode(int splitFeature, double splitValue, IsoNode left, IsoNode right) {
            this.splitFeature = splitFeature;
            this.splitValue = splitValue;
            this.left = left;
            this.right = right;
            this.size = 0;
        }

        boolean isLeaf() {
            return left == null && right == null;
        }
    }

    private final int numTrees;
    private final int sampleSize;
    private final long seed;
    private final List<IsoNode> trees = new ArrayList<>();
    private double cFactor = 1.0;

    public IsolationForest(int numTrees, int sampleSize, long seed) {
        this.numTrees = Math.max(10, numTrees);
        this.sampleSize = Math.max(8, sampleSize);
        this.seed = seed;
    }

    public void fit(double[][] X) {
        trees.clear();
        Random rng = new Random(seed);
        int n = X.length;
        int m = Math.min(sampleSize, n);
        int heightLimit = (int) Math.ceil(Math.log(m) / Math.log(2.0));
        this.cFactor = averagePathLength(m);

        for (int t = 0; t < numTrees; t++) {
            double[][] sub = new double[m][];
            for (int i = 0; i < m; i++) {
                sub[i] = X[rng.nextInt(n)];
            }
            trees.add(buildTree(sub, 0, heightLimit, rng));
        }
    }

    public double anomalyScore(double[] x) {
        double sumPath = 0.0;
        for (IsoNode root : trees) {
            sumPath += pathLength(x, root, 0);
        }
        double avgPath = sumPath / trees.size();
        return Math.pow(2.0, -avgPath / Math.max(1e-9, cFactor));
    }

    private IsoNode buildTree(double[][] rows, int depth, int heightLimit, Random rng) {
        if (depth >= heightLimit || rows.length <= 1) {
            return new IsoNode(rows.length);
        }
        int dim = rows[0].length;
        int feat = rng.nextInt(dim);
        double min = Double.POSITIVE_INFINITY;
        double max = Double.NEGATIVE_INFINITY;
        for (double[] r : rows) {
            if (r[feat] < min) min = r[feat];
            if (r[feat] > max) max = r[feat];
        }
        if (max <= min) {
            return new IsoNode(rows.length);
        }
        double split = min + rng.nextDouble() * (max - min);
        List<double[]> left = new ArrayList<>();
        List<double[]> right = new ArrayList<>();
        for (double[] r : rows) {
            if (r[feat] < split) left.add(r);
            else right.add(r);
        }
        return new IsoNode(
                feat,
                split,
                buildTree(left.toArray(new double[0][]), depth + 1, heightLimit, rng),
                buildTree(right.toArray(new double[0][]), depth + 1, heightLimit, rng));
    }

    private double pathLength(double[] x, IsoNode node, int depth) {
        if (node.isLeaf()) {
            return depth + averagePathLength(node.size);
        }
        if (x[node.splitFeature] < node.splitValue) {
            return pathLength(x, node.left, depth + 1);
        }
        return pathLength(x, node.right, depth + 1);
    }

    private static double averagePathLength(int n) {
        if (n <= 1) return 0.0;
        if (n == 2) return 1.0;
        double harmonic = Math.log(n - 1.0) + 0.5772156649;
        return 2.0 * harmonic - (2.0 * (n - 1.0) / n);
    }
}
