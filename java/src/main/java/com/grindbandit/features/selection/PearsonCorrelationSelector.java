package com.grindbandit.features.selection;

import java.util.Arrays;

/**
 * Ranks and selects top-k context features by absolute Pearson correlation
 * with a continuous or binary reward signal.
 */
public final class PearsonCorrelationSelector {

    private PearsonCorrelationSelector() {}

    public static double[] featureCorrelations(double[][] features, double[] target) {
        int n = features.length;
        int d = features[0].length;
        double[] corr = new double[d];
        double tMean = mean(target);
        double tVar = 0.0;
        for (double y : target) {
            double dy = y - tMean;
            tVar += dy * dy;
        }
        for (int j = 0; j < d; j++) {
            double xSum = 0.0;
            for (int i = 0; i < n; i++) xSum += features[i][j];
            double xMean = xSum / n;
            double num = 0.0;
            double xVar = 0.0;
            for (int i = 0; i < n; i++) {
                double dx = features[i][j] - xMean;
                double dy = target[i] - tMean;
                num += dx * dy;
                xVar += dx * dx;
            }
            double denom = Math.sqrt(xVar * tVar);
            corr[j] = denom <= 1e-15 ? 0.0 : num / denom;
        }
        return corr;
    }

    public static int[] topK(double[][] features, double[] target, int k) {
        double[] corr = featureCorrelations(features, target);
        Integer[] order = new Integer[corr.length];
        for (int i = 0; i < corr.length; i++) order[i] = i;
        Arrays.sort(order, (i, j) -> Double.compare(Math.abs(corr[j]), Math.abs(corr[i])));
        int limit = Math.min(k, corr.length);
        int[] out = new int[limit];
        for (int i = 0; i < limit; i++) out[i] = order[i];
        return out;
    }

    private static double mean(double[] arr) {
        double s = 0.0;
        for (double v : arr) s += v;
        return s / arr.length;
    }
}
