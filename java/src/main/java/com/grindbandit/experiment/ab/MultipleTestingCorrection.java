package com.grindbandit.experiment.ab;

import java.util.Arrays;

/**
 * Family-wise error rate and false discovery rate adjustments for multi-arm
 * experiment comparisons: Bonferroni, Holm-Bonferroni, and Benjamini-Hochberg.
 */
public final class MultipleTestingCorrection {

    private MultipleTestingCorrection() {}

    public static double[] bonferroni(double[] pValues) {
        int m = pValues.length;
        double[] adj = new double[m];
        for (int i = 0; i < m; i++) adj[i] = Math.min(1.0, pValues[i] * m);
        return adj;
    }

    public static double[] holm(double[] pValues) {
        int m = pValues.length;
        Integer[] order = sortedIndices(pValues);
        double[] adj = new double[m];
        double runningMax = 0.0;
        for (int rank = 0; rank < m; rank++) {
            int idx = order[rank];
            double val = (m - rank) * pValues[idx];
            runningMax = Math.max(runningMax, val);
            adj[idx] = Math.min(1.0, runningMax);
        }
        return adj;
    }

    public static double[] benjaminiHochberg(double[] pValues) {
        int m = pValues.length;
        Integer[] order = sortedIndices(pValues);
        double[] adj = new double[m];
        double runningMin = 1.0;
        for (int rank = m - 1; rank >= 0; rank--) {
            int idx = order[rank];
            double val = (m * pValues[idx]) / (rank + 1.0);
            runningMin = Math.min(runningMin, val);
            adj[idx] = Math.min(1.0, runningMin);
        }
        return adj;
    }

    public static boolean[] reject(double[] adjustedPValues, double alpha) {
        boolean[] out = new boolean[adjustedPValues.length];
        for (int i = 0; i < out.length; i++) out[i] = adjustedPValues[i] <= alpha;
        return out;
    }

    private static Integer[] sortedIndices(double[] pValues) {
        Integer[] order = new Integer[pValues.length];
        for (int i = 0; i < pValues.length; i++) order[i] = i;
        Arrays.sort(order, (i, j) -> Double.compare(pValues[i], pValues[j]));
        return order;
    }
}
