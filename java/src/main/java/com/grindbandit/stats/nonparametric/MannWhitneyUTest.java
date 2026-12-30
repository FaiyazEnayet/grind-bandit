package com.grindbandit.stats.nonparametric;

import com.grindbandit.math.special.SpecialFunctions;
import java.util.Arrays;

/**
 * Two-sample Mann-Whitney U rank-sum test with normal approximation p-value
 * for skewed experiment reward comparisons.
 */
public final class MannWhitneyUTest {

    public static final class Result {
        public final double uStatistic;
        public final double zScore;
        public final double pValueTwoSided;

        public Result(double uStatistic, double zScore, double pValueTwoSided) {
            this.uStatistic = uStatistic;
            this.zScore = zScore;
            this.pValueTwoSided = pValueTwoSided;
        }
    }

    private MannWhitneyUTest() {}

    public static Result test(double[] a, double[] b) {
        int n1 = a.length;
        int n2 = b.length;
        int n = n1 + n2;
        double[] combined = new double[n];
        int[] groups = new int[n];
        System.arraycopy(a, 0, combined, 0, n1);
        System.arraycopy(b, 0, combined, n1, n2);
        Arrays.fill(groups, n1, n, 1);

        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        Arrays.sort(order, (i, j) -> Double.compare(combined[i], combined[j]));

        double[] ranks = new double[n];
        int i = 0;
        while (i < n) {
            int j = i;
            while (j < n && combined[order[j]] == combined[order[i]]) j++;
            double avgRank = 0.5 * (i + 1 + j);
            for (int k = i; k < j; k++) ranks[order[k]] = avgRank;
            i = j;
        }
        double r1 = 0.0;
        for (int idx = 0; idx < n1; idx++) r1 += ranks[idx];
        double u1 = r1 - n1 * (n1 + 1.0) / 2.0;
        double meanU = (double) n1 * n2 / 2.0;
        double sdU = Math.sqrt((double) n1 * n2 * (n + 1.0) / 12.0);
        double z = sdU > 1e-12 ? (u1 - meanU) / sdU : 0.0;
        double p = SpecialFunctions.erfc(Math.abs(z) / Math.sqrt(2.0));
        return new Result(u1, z, p);
    }
}
