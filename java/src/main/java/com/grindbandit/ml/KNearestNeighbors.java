package com.grindbandit.ml;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import java.util.Arrays;

/**
 * K-Nearest Neighbors regressor and classifier supporting uniform and inverse-distance weighting.
 */
public final class KNearestNeighbors {

    private final int k;
    private final boolean distanceWeighted;
    private double[][] trainX;
    private double[] trainY;
    private boolean fitted;

    public KNearestNeighbors(int k, boolean distanceWeighted) {
        this.k = MathGuards.requirePositiveInt(k, "k");
        this.distanceWeighted = distanceWeighted;
    }

    public KNearestNeighbors fit(double[][] x, double[] y) {
        MathGuards.requireNonNull(x, "x");
        MathGuards.requireNonEmpty(y, "y");
        if (x.length != y.length) {
            throw new IllegalArgumentException("Row count mismatch");
        }
        this.trainX = new double[x.length][];
        for (int i = 0; i < x.length; i++) {
            this.trainX[i] = x[i].clone();
        }
        this.trainY = y.clone();
        this.fitted = true;
        return this;
    }

    public double predictRegression(double[] query) {
        if (!fitted) {
            throw new IllegalStateException("KNearestNeighbors has not been fitted");
        }
        int n = trainX.length;
        int effK = Math.min(k, n);
        double[] dists = new double[n];
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            dists[i] = VectorOps.distance2(query, trainX[i]);
            order[i] = i;
        }
        Arrays.sort(order, (i, j) -> Double.compare(dists[i], dists[j]));
        double wSum = 0.0;
        double wySum = 0.0;
        for (int t = 0; t < effK; t++) {
            int idx = order[t];
            double w = distanceWeighted ? 1.0 / Math.max(1e-9, dists[idx]) : 1.0;
            wSum += w;
            wySum += w * trainY[idx];
        }
        return wySum / wSum;
    }

    public double[] predictRegressionAll(double[][] queries) {
        double[] out = new double[queries.length];
        for (int i = 0; i < queries.length; i++) {
            out[i] = predictRegression(queries[i]);
        }
        return out;
    }
}
