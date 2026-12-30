package com.grindbandit.data;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import java.util.Arrays;

/**
 * Stateful column-wise quantile outlier clipper (winsorizer).
 */
public final class OutlierClipper {

    private final double lowerPct;
    private final double upperPct;
    private double[] lowerBounds;
    private double[] upperBounds;
    private boolean fitted;

    public OutlierClipper(double lowerPct, double upperPct) {
        if (lowerPct < 0.0 || upperPct > 100.0 || lowerPct >= upperPct) {
            throw new IllegalArgumentException("Invalid percentile range");
        }
        this.lowerPct = lowerPct;
        this.upperPct = upperPct;
    }

    public OutlierClipper fit(double[][] x) {
        MathGuards.requireNonNull(x, "x");
        int rows = x.length;
        int cols = x[0].length;
        lowerBounds = new double[cols];
        upperBounds = new double[cols];
        double[] col = new double[rows];
        for (int c = 0; c < cols; c++) {
            for (int r = 0; r < rows; r++) {
                col[r] = MathGuards.requireFinite(x[r][c], "x[" + r + "][" + c + "]");
            }
            Arrays.sort(col);
            lowerBounds[c] = DescriptiveStats.percentileSorted(col, lowerPct);
            upperBounds[c] = DescriptiveStats.percentileSorted(col, upperPct);
        }
        fitted = true;
        return this;
    }

    public double[][] transform(double[][] x) {
        if (!fitted) {
            throw new IllegalStateException("OutlierClipper has not been fitted");
        }
        double[][] out = new double[x.length][lowerBounds.length];
        for (int r = 0; r < x.length; r++) {
            for (int c = 0; c < lowerBounds.length; c++) {
                out[r][c] = MathGuards.clamp(x[r][c], lowerBounds[c], upperBounds[c]);
            }
        }
        return out;
    }

    public double[][] fitTransform(double[][] x) {
        return fit(x).transform(x);
    }

    public double[] lowerBounds() {
        return lowerBounds.clone();
    }

    public double[] upperBounds() {
        return upperBounds.clone();
    }
}
