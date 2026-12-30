package com.grindbandit.stats.nonparametric;

import java.util.Arrays;

/**
 * Spearman rank correlation coefficient with tie-averaging support.
 */
public final class SpearmanRankTest {

    private SpearmanRankTest() {}

    public static double correlation(double[] x, double[] y) {
        double[] rx = rankWithTies(x);
        double[] ry = rankWithTies(y);
        return pearson(rx, ry);
    }

    public static double[] rankWithTies(double[] values) {
        int n = values.length;
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> Double.compare(values[a], values[b]));

        double[] ranks = new double[n];
        int i = 0;
        while (i < n) {
            int j = i;
            while (j < n && values[order[j]] == values[order[i]]) j++;
            double avg = 0.5 * (i + 1 + j);
            for (int k = i; k < j; k++) ranks[order[k]] = avg;
            i = j;
        }
        return ranks;
    }

    private static double pearson(double[] x, double[] y) {
        int n = x.length;
        double mx = 0.0, my = 0.0;
        for (int i = 0; i < n; i++) { mx += x[i]; my += y[i]; }
        mx /= n; my /= n;
        double num = 0.0, dx2 = 0.0, dy2 = 0.0;
        for (int i = 0; i < n; i++) {
            double dx = x[i] - mx;
            double dy = y[i] - my;
            num += dx * dy;
            dx2 += dx * dx;
            dy2 += dy * dy;
        }
        double denom = Math.sqrt(dx2 * dy2);
        return denom > 1e-12 ? num / denom : 0.0;
    }
}
