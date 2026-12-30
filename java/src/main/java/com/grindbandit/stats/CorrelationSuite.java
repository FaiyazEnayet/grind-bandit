package com.grindbandit.stats;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;
import java.util.Arrays;

/**
 * Correlation and association metrics (Pearson, Spearman, Kendall tau-b,
 * distance correlation, partial correlation, and correlation matrix).
 */
public final class CorrelationSuite {

    private CorrelationSuite() {
    }

    public static double pearson(double[] x, double[] y) {
        return DescriptiveStats.pearsonCorrelation(x, y);
    }

    /**
     * Fisher z-transform confidence interval for Pearson correlation r.
     */
    public static double[] pearsonCi(double r, int n, double alpha) {
        MathGuards.requireClosedInterval(r, -1.0, 1.0, "r");
        MathGuards.requireAtLeast(n, 4, "n");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        double clamped = MathGuards.clamp(r, -1.0 + 1e-12, 1.0 - 1e-12);
        double z = 0.5 * Math.log((1.0 + clamped) / (1.0 - clamped));
        double se = 1.0 / Math.sqrt(n - 3.0);
        double zCrit = SpecialFunctions.normInv(1.0 - 0.5 * alpha);
        return new double[]{Math.tanh(z - zCrit * se), Math.tanh(z + zCrit * se)};
    }

    public static double[] averageRanks(double[] values) {
        MathGuards.requireNonEmpty(values, "values");
        int n = values.length;
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            MathGuards.requireFinite(values[i], "values[" + i + "]");
            order[i] = i;
        }
        Arrays.sort(order, (i, j) -> Double.compare(values[i], values[j]));
        double[] ranks = new double[n];
        int i = 0;
        while (i < n) {
            int j = i;
            while (j + 1 < n && values[order[j + 1]] == values[order[i]]) {
                j++;
            }
            double avg = 0.5 * (i + j) + 1.0;
            for (int k = i; k <= j; k++) {
                ranks[order[k]] = avg;
            }
            i = j + 1;
        }
        return ranks;
    }

    public static double spearman(double[] x, double[] y) {
        MathGuards.requireSameLength(x, y, "x", "y");
        return DescriptiveStats.pearsonCorrelation(averageRanks(x), averageRanks(y));
    }

    /**
     * Kendall's tau-b rank correlation accounting for ties in both variables.
     */
    public static double kendallTauB(double[] x, double[] y) {
        MathGuards.requireSameLength(x, y, "x", "y");
        int n = x.length;
        if (n < 2) {
            throw new IllegalArgumentException("At least 2 observations required");
        }
        long concordant = 0;
        long discordant = 0;
        long tiesX = 0;
        long tiesY = 0;
        for (int i = 0; i < n; i++) {
            MathGuards.requireFinite(x[i], "x[" + i + "]");
            MathGuards.requireFinite(y[i], "y[" + i + "]");
            for (int j = i + 1; j < n; j++) {
                int dx = Double.compare(x[i], x[j]);
                int dy = Double.compare(y[i], y[j]);
                if (dx == 0 && dy == 0) {
                    tiesX++;
                    tiesY++;
                } else if (dx == 0) {
                    tiesX++;
                } else if (dy == 0) {
                    tiesY++;
                } else if (dx == dy) {
                    concordant++;
                } else {
                    discordant++;
                }
            }
        }
        long n0 = (long) n * (n - 1) / 2;
        double denom = Math.sqrt((double) (n0 - tiesX) * (n0 - tiesY));
        if (denom == 0.0) {
            return 0.0;
        }
        return (concordant - discordant) / denom;
    }

    /**
     * First-order partial Pearson correlation r_{xy.z}.
     */
    public static double partialPearson(double[] x, double[] y, double[] z) {
        MathGuards.requireSameLength(x, y, "x", "y");
        MathGuards.requireSameLength(x, z, "x", "z");
        double rxy = pearson(x, y);
        double rxz = pearson(x, z);
        double ryz = pearson(y, z);
        double denom = Math.sqrt(Math.max(0.0, (1.0 - rxz * rxz) * (1.0 - ryz * ryz)));
        if (denom < 1e-12) {
            return 0.0;
        }
        return MathGuards.clamp((rxy - rxz * ryz) / denom, -1.0, 1.0);
    }

    /**
     * Computes pairwise Pearson correlation matrix across columns of a data matrix.
     */
    public static double[][] correlationMatrix(double[][] matrix) {
        MathGuards.requireNonNull(matrix, "matrix");
        if (matrix.length < 2 || matrix[0].length == 0) {
            throw new IllegalArgumentException("Matrix must have >= 2 rows and >= 1 column");
        }
        int rows = matrix.length;
        int cols = matrix[0].length;
        double[][] columns = new double[cols][rows];
        for (int r = 0; r < rows; r++) {
            if (matrix[r].length != cols) {
                throw new IllegalArgumentException("Ragged matrix at row " + r);
            }
            for (int c = 0; c < cols; c++) {
                columns[c][r] = MathGuards.requireFinite(matrix[r][c], "matrix[" + r + "][" + c + "]");
            }
        }
        double[][] corr = new double[cols][cols];
        for (int i = 0; i < cols; i++) {
            corr[i][i] = 1.0;
            for (int j = i + 1; j < cols; j++) {
                double val = pearson(columns[i], columns[j]);
                corr[i][j] = val;
                corr[j][i] = val;
            }
        }
        return corr;
    }

    /**
     * Distance correlation between two 1D samples (0 iff independent asymptotically).
     */
    public static double distanceCorrelation(double[] x, double[] y) {
        MathGuards.requireSameLength(x, y, "x", "y");
        int n = x.length;
        if (n < 2) {
            throw new IllegalArgumentException("At least 2 observations required");
        }
        double[][] a = doubleCenteredDistanceMatrix(x);
        double[][] b = doubleCenteredDistanceMatrix(y);
        double dCov2 = 0.0;
        double dVarX2 = 0.0;
        double dVarY2 = 0.0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                dCov2 += a[i][j] * b[i][j];
                dVarX2 += a[i][j] * a[i][j];
                dVarY2 += b[i][j] * b[i][j];
            }
        }
        double denom = Math.sqrt(Math.max(0.0, dVarX2) * Math.max(0.0, dVarY2));
        if (denom <= 1e-18) {
            return 0.0;
        }
        return Math.sqrt(Math.max(0.0, dCov2) / denom);
    }

    private static double[][] doubleCenteredDistanceMatrix(double[] x) {
        int n = x.length;
        double[][] d = new double[n][n];
        double[] rowMean = new double[n];
        double grand = 0.0;
        for (int i = 0; i < n; i++) {
            double s = 0.0;
            for (int j = 0; j < n; j++) {
                double dist = Math.abs(x[i] - x[j]);
                d[i][j] = dist;
                s += dist;
            }
            rowMean[i] = s / n;
            grand += rowMean[i];
        }
        grand /= n;
        double[][] centered = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                centered[i][j] = d[i][j] - rowMean[i] - rowMean[j] + grand;
            }
        }
        return centered;
    }
}
