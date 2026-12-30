package com.grindbandit.stats.nonparametric;

import com.grindbandit.math.special.SpecialFunctions;
import java.util.ArrayList;
import java.util.List;

/**
 * Paired Wilcoxon signed-rank test comparing before/after policy reward pairs.
 */
public final class WilcoxonSignedRankTest {

    public static final class Result {
        public final double wStatistic;
        public final double zScore;
        public final double pValueTwoSided;

        public Result(double wStatistic, double zScore, double pValueTwoSided) {
            this.wStatistic = wStatistic;
            this.zScore = zScore;
            this.pValueTwoSided = pValueTwoSided;
        }
    }

    private WilcoxonSignedRankTest() {}

    public static Result test(double[] x, double[] y) {
        List<Double> diffs = new ArrayList<>();
        for (int i = 0; i < Math.min(x.length, y.length); i++) {
            double d = x[i] - y[i];
            if (Math.abs(d) > 1e-15) diffs.add(d);
        }
        int n = diffs.size();
        if (n == 0) return new Result(0.0, 0.0, 1.0);
        double[] absDiffs = new double[n];
        for (int i = 0; i < n; i++) absDiffs[i] = Math.abs(diffs.get(i));
        double[] ranks = SpearmanRankTest.rankWithTies(absDiffs);

        double wPos = 0.0;
        double wNeg = 0.0;
        for (int i = 0; i < n; i++) {
            if (diffs.get(i) > 0.0) wPos += ranks[i];
            else wNeg += ranks[i];
        }
        double w = Math.min(wPos, wNeg);
        double meanW = n * (n + 1.0) / 4.0;
        double sdW = Math.sqrt(n * (n + 1.0) * (2.0 * n + 1.0) / 24.0);
        double z = sdW > 1e-12 ? (w - meanW) / sdW : 0.0;
        double p = SpecialFunctions.erfc(Math.abs(z) / Math.sqrt(2.0));
        return new Result(w, z, p);
    }
}
