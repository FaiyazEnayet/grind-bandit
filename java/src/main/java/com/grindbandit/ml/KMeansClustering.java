package com.grindbandit.ml;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;

/**
 * K-Means clustering with k-means++ initialization for learner segmentation
 * and cluster-based policy stratification.
 */
public final class KMeansClustering {

    private final int k;
    private final int maxIter;
    private final long seed;
    private double[][] centroids;
    private double inertia;
    private boolean fitted;

    public KMeansClustering(int k, int maxIter, long seed) {
        this.k = MathGuards.requirePositiveInt(k, "k");
        this.maxIter = MathGuards.requirePositiveInt(maxIter, "maxIter");
        this.seed = seed;
    }

    public KMeansClustering fit(double[][] x) {
        MathGuards.requireNonNull(x, "x");
        int n = x.length;
        if (n < k) {
            throw new IllegalArgumentException("nSamples (" + n + ") must be >= k (" + k + ")");
        }
        int d = x[0].length;
        DeterministicRng rng = new DeterministicRng(seed);
        this.centroids = initKMeansPlusPlus(x, rng);
        int[] labels = new int[n];
        java.util.Arrays.fill(labels, -1);

        for (int iter = 0; iter < maxIter; iter++) {
            boolean changed = false;
            double totalInertia = 0.0;
            for (int i = 0; i < n; i++) {
                int best = nearestCentroid(x[i]);
                double dist = VectorOps.distance2(x[i], centroids[best]);
                totalInertia += dist * dist;
                if (best != labels[i]) {
                    labels[i] = best;
                    changed = true;
                }
            }
            this.inertia = totalInertia;
            if (!changed) {
                break;
            }
            double[][] next = new double[k][d];
            int[] counts = new int[k];
            for (int i = 0; i < n; i++) {
                int c = labels[i];
                counts[c]++;
                for (int j = 0; j < d; j++) {
                    next[c][j] += x[i][j];
                }
            }
            for (int c = 0; c < k; c++) {
                if (counts[c] == 0) {
                    next[c] = VectorOps.copy(x[rng.nextInt(n)]);
                } else {
                    for (int j = 0; j < d; j++) {
                        next[c][j] /= counts[c];
                    }
                }
            }
            this.centroids = next;
        }
        this.fitted = true;
        return this;
    }

    public int predict(double[] row) {
        if (!fitted) {
            throw new IllegalStateException("KMeansClustering has not been fitted");
        }
        return nearestCentroid(row);
    }

    public int[] predictAll(double[][] x) {
        int[] out = new int[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = predict(x[i]);
        }
        return out;
    }

    public double inertia() {
        return inertia;
    }

    public double[][] centroids() {
        double[][] copy = new double[centroids.length][];
        for (int i = 0; i < centroids.length; i++) {
            copy[i] = centroids[i].clone();
        }
        return copy;
    }

    private double[][] initKMeansPlusPlus(double[][] x, DeterministicRng rng) {
        int n = x.length;
        double[][] init = new double[k][];
        init[0] = VectorOps.copy(x[rng.nextInt(n)]);
        double[] minDistSq = new double[n];
        for (int c = 1; c < k; c++) {
            double total = 0.0;
            for (int i = 0; i < n; i++) {
                double best = Double.POSITIVE_INFINITY;
                for (int j = 0; j < c; j++) {
                    double d = VectorOps.distance2(x[i], init[j]);
                    best = Math.min(best, d * d);
                }
                minDistSq[i] = best;
                total += best;
            }
            if (total <= 1e-18) {
                init[c] = VectorOps.copy(x[rng.nextInt(n)]);
                continue;
            }
            double target = rng.nextDouble() * total;
            double cum = 0.0;
            int picked = n - 1;
            for (int i = 0; i < n; i++) {
                cum += minDistSq[i];
                if (cum >= target) {
                    picked = i;
                    break;
                }
            }
            init[c] = VectorOps.copy(x[picked]);
        }
        return init;
    }

    private int nearestCentroid(double[] row) {
        int best = 0;
        double bestDist = Double.POSITIVE_INFINITY;
        for (int c = 0; c < centroids.length; c++) {
            double d = VectorOps.distance2(row, centroids[c]);
            if (d < bestDist) {
                bestDist = d;
                best = c;
            }
        }
        return best;
    }
}
