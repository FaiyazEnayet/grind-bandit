package com.grindbandit.data;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.List;

/**
 * Handles NaN missing-value imputation using column mean, median, or constant fill.
 */
public final class DataImputer {

    public enum Strategy {
        MEAN,
        MEDIAN,
        CONSTANT
    }

    private final Strategy strategy;
    private final double constantValue;
    private double[] fillValues;
    private boolean fitted;

    public DataImputer(Strategy strategy) {
        this(strategy, 0.0);
    }

    public DataImputer(Strategy strategy, double constantValue) {
        this.strategy = MathGuards.requireNonNull(strategy, "strategy");
        this.constantValue = MathGuards.requireFinite(constantValue, "constantValue");
    }

    public DataImputer fit(double[][] x) {
        MathGuards.requireNonNull(x, "x");
        if (x.length == 0 || x[0].length == 0) {
            throw new IllegalArgumentException("Input matrix must be non-empty");
        }
        int cols = x[0].length;
        fillValues = new double[cols];
        for (int c = 0; c < cols; c++) {
            if (strategy == Strategy.CONSTANT) {
                fillValues[c] = constantValue;
                continue;
            }
            List<Double> observed = new ArrayList<>();
            for (double[] row : x) {
                if (Double.isFinite(row[c])) {
                    observed.add(row[c]);
                }
            }
            if (observed.isEmpty()) {
                fillValues[c] = constantValue;
            } else {
                double[] arr = MathGuards.toDoubleArray(observed, "col" + c);
                fillValues[c] = strategy == Strategy.MEAN
                        ? DescriptiveStats.mean(arr)
                        : DescriptiveStats.median(arr);
            }
        }
        fitted = true;
        return this;
    }

    public double[][] transform(double[][] x) {
        if (!fitted) {
            throw new IllegalStateException("DataImputer has not been fitted");
        }
        double[][] out = new double[x.length][fillValues.length];
        for (int r = 0; r < x.length; r++) {
            for (int c = 0; c < fillValues.length; c++) {
                out[r][c] = Double.isFinite(x[r][c]) ? x[r][c] : fillValues[c];
            }
        }
        return out;
    }

    public double[][] fitTransform(double[][] x) {
        return fit(x).transform(x);
    }

    public double[] fillValues() {
        if (!fitted) {
            throw new IllegalStateException("DataImputer has not been fitted");
        }
        return fillValues.clone();
    }
}
