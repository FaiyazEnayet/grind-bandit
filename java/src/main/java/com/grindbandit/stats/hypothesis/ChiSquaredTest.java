package com.grindbandit.stats.hypothesis;

import com.grindbandit.math.special.SpecialFunctions;

/**
 * Pearson chi-squared goodness-of-fit and contingency-table independence tests,
 * including Yates continuity correction for 2x2 tables and Cramer's V effect size.
 */
public final class ChiSquaredTest {

    public static final class Result {
        public final double statistic;
        public final int degreesOfFreedom;
        public final double pValue;
        public final double cramersV;

        public Result(double statistic, int degreesOfFreedom, double pValue, double cramersV) {
            this.statistic = statistic;
            this.degreesOfFreedom = degreesOfFreedom;
            this.pValue = pValue;
            this.cramersV = cramersV;
        }
    }

    private ChiSquaredTest() {}

    public static Result goodnessOfFit(double[] observed, double[] expected) {
        if (observed == null || expected == null || observed.length != expected.length || observed.length < 2) {
            throw new IllegalArgumentException("Observed and expected arrays must match with length >= 2");
        }
        double stat = 0.0;
        for (int i = 0; i < observed.length; i++) {
            if (expected[i] <= 0.0) {
                throw new IllegalArgumentException("Expected frequencies must be strictly positive");
            }
            double diff = observed[i] - expected[i];
            stat += (diff * diff) / expected[i];
        }
        int df = observed.length - 1;
        double pVal = upperTailChiSquared(stat, df);
        return new Result(stat, df, pVal, Double.NaN);
    }

    public static Result independence(long[][] table, boolean yatesCorrection) {
        if (table == null || table.length < 2 || table[0].length < 2) {
            throw new IllegalArgumentException("Contingency table must be at least 2x2");
        }
        int rows = table.length;
        int cols = table[0].length;
        double[] rowSums = new double[rows];
        double[] colSums = new double[cols];
        double total = 0.0;

        for (int r = 0; r < rows; r++) {
            if (table[r].length != cols) {
                throw new IllegalArgumentException("Contingency table must be rectangular");
            }
            for (int c = 0; c < cols; c++) {
                if (table[r][c] < 0) {
                    throw new IllegalArgumentException("Table counts cannot be negative");
                }
                rowSums[r] += table[r][c];
                colSums[c] += table[r][c];
                total += table[r][c];
            }
        }
        if (total <= 0.0) {
            return new Result(0.0, (rows - 1) * (cols - 1), 1.0, 0.0);
        }

        boolean applyYates = yatesCorrection && rows == 2 && cols == 2;
        double stat = 0.0;
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                double exp = (rowSums[r] * colSums[c]) / total;
                if (exp <= 1e-15) continue;
                double diff = Math.abs(table[r][c] - exp);
                if (applyYates) diff = Math.max(0.0, diff - 0.5);
                stat += (diff * diff) / exp;
            }
        }
        int df = (rows - 1) * (cols - 1);
        double pVal = upperTailChiSquared(stat, df);
        int minDim = Math.min(rows - 1, cols - 1);
        double cramersV = minDim <= 0 ? 0.0 : Math.sqrt(stat / (total * minDim));
        return new Result(stat, df, pVal, cramersV);
    }

    public static double upperTailChiSquared(double x, int df) {
        if (x <= 0.0) return 1.0;
        if (df <= 0) return 0.0;
        double cdf = SpecialFunctions.regularizedGammaP(0.5 * df, 0.5 * x);
        return Math.max(0.0, Math.min(1.0, 1.0 - cdf));
    }
}
