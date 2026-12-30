package com.grindbandit.features;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import java.util.Arrays;

/**
 * Stateful numerical feature scalers (standard, min-max, robust IQR, L2 row normalization).
 */
public final class FeatureScaler {

    public enum Mode {
        STANDARD,
        MIN_MAX,
        ROBUST,
        MAX_ABS
    }

    private final Mode mode;
    private double[] shift;
    private double[] scale;
    private boolean fitted;

    public FeatureScaler(Mode mode) {
        this.mode = MathGuards.requireNonNull(mode, "mode");
        this.fitted = false;
    }

    public FeatureScaler fit(double[][] x) {
        validateMatrix(x);
        int rows = x.length;
        int cols = x[0].length;
        shift = new double[cols];
        scale = new double[cols];
        double[] col = new double[rows];
        for (int c = 0; c < cols; c++) {
            for (int r = 0; r < rows; r++) {
                col[r] = x[r][c];
            }
            switch (mode) {
                case STANDARD -> {
                    shift[c] = DescriptiveStats.mean(col);
                    Double sd = DescriptiveStats.sampleStdDev(col);
                    scale[c] = (sd == null || sd <= 1e-12) ? 1.0 : sd;
                }
                case MIN_MAX -> {
                    double lo = Double.POSITIVE_INFINITY;
                    double hi = Double.NEGATIVE_INFINITY;
                    for (double v : col) {
                        lo = Math.min(lo, v);
                        hi = Math.max(hi, v);
                    }
                    shift[c] = lo;
                    double span = hi - lo;
                    scale[c] = span <= 1e-12 ? 1.0 : span;
                }
                case ROBUST -> {
                    double[] sorted = col.clone();
                    Arrays.sort(sorted);
                    shift[c] = DescriptiveStats.percentileSorted(sorted, 50.0);
                    double iqr = DescriptiveStats.percentileSorted(sorted, 75.0)
                            - DescriptiveStats.percentileSorted(sorted, 25.0);
                    scale[c] = iqr <= 1e-12 ? 1.0 : iqr;
                }
                case MAX_ABS -> {
                    double maxAbs = 0.0;
                    for (double v : col) {
                        maxAbs = Math.max(maxAbs, Math.abs(v));
                    }
                    shift[c] = 0.0;
                    scale[c] = maxAbs <= 1e-12 ? 1.0 : maxAbs;
                }
            }
        }
        fitted = true;
        return this;
    }

    public double[][] transform(double[][] x) {
        ensureFitted();
        validateMatrix(x);
        int cols = x[0].length;
        if (cols != shift.length) {
            throw new IllegalArgumentException("Expected " + shift.length + " columns, got " + cols);
        }
        double[][] out = new double[x.length][cols];
        for (int r = 0; r < x.length; r++) {
            out[r] = transformRow(x[r]);
        }
        return out;
    }

    public double[] transformRow(double[] row) {
        ensureFitted();
        MathGuards.requireMatchingDimension(row, shift.length, "row");
        double[] out = new double[row.length];
        for (int c = 0; c < row.length; c++) {
            out[c] = (MathGuards.requireFinite(row[c], "row[" + c + "]") - shift[c]) / scale[c];
        }
        return out;
    }

    public double[][] fitTransform(double[][] x) {
        return fit(x).transform(x);
    }

    public double[] inverseTransformRow(double[] scaled) {
        ensureFitted();
        MathGuards.requireMatchingDimension(scaled, shift.length, "scaled");
        double[] out = new double[scaled.length];
        for (int c = 0; c < scaled.length; c++) {
            out[c] = scaled[c] * scale[c] + shift[c];
        }
        return out;
    }

    public double[] shift() {
        ensureFitted();
        return shift.clone();
    }

    public double[] scale() {
        ensureFitted();
        return scale.clone();
    }

    public Mode mode() {
        return mode;
    }

    private void ensureFitted() {
        if (!fitted) {
            throw new IllegalStateException("FeatureScaler has not been fitted");
        }
    }

    private static void validateMatrix(double[][] x) {
        MathGuards.requireNonNull(x, "x");
        if (x.length == 0 || x[0].length == 0) {
            throw new IllegalArgumentException("Feature matrix must be non-empty");
        }
        int cols = x[0].length;
        for (int r = 0; r < x.length; r++) {
            if (x[r] == null || x[r].length != cols) {
                throw new IllegalArgumentException("Ragged feature matrix at row " + r);
            }
            MathGuards.requireFiniteVector(x[r], "x[" + r + "]");
        }
    }
}
