package com.grindbandit.features;

import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.List;

/**
 * Degree-2 polynomial and pairwise interaction feature expansion with optional bias term.
 */
public final class PolynomialFeatures {

    private final boolean includeBias;
    private final boolean interactionOnly;

    public PolynomialFeatures(boolean includeBias, boolean interactionOnly) {
        this.includeBias = includeBias;
        this.interactionOnly = interactionOnly;
    }

    public int outputDimension(int inputDim) {
        MathGuards.requirePositiveInt(inputDim, "inputDim");
        int d = inputDim;
        int pairs = d * (d - 1) / 2;
        int squares = interactionOnly ? 0 : d;
        return (includeBias ? 1 : 0) + d + squares + pairs;
    }

    public double[] transformRow(double[] row) {
        MathGuards.requireNonEmpty(row, "row");
        MathGuards.requireFiniteVector(row, "row");
        int d = row.length;
        double[] out = new double[outputDimension(d)];
        int pos = 0;
        if (includeBias) {
            out[pos++] = 1.0;
        }
        for (int i = 0; i < d; i++) {
            out[pos++] = row[i];
        }
        if (!interactionOnly) {
            for (int i = 0; i < d; i++) {
                out[pos++] = row[i] * row[i];
            }
        }
        for (int i = 0; i < d; i++) {
            for (int j = i + 1; j < d; j++) {
                out[pos++] = row[i] * row[j];
            }
        }
        return out;
    }

    public double[][] transform(double[][] x) {
        MathGuards.requireNonNull(x, "x");
        if (x.length == 0) {
            throw new IllegalArgumentException("Input matrix must be non-empty");
        }
        int expectedDim = x[0].length;
        double[][] out = new double[x.length][];
        for (int r = 0; r < x.length; r++) {
            MathGuards.requireMatchingDimension(x[r], expectedDim, "x[" + r + "]");
            out[r] = transformRow(x[r]);
        }
        return out;
    }

    public List<String> featureNames(List<String> baseNames) {
        MathGuards.requireNonEmpty(baseNames, "baseNames");
        int d = baseNames.size();
        List<String> names = new ArrayList<>(outputDimension(d));
        if (includeBias) {
            names.add("bias");
        }
        names.addAll(baseNames);
        if (!interactionOnly) {
            for (int i = 0; i < d; i++) {
                names.add(baseNames.get(i) + "^2");
            }
        }
        for (int i = 0; i < d; i++) {
            for (int j = i + 1; j < d; j++) {
                names.add(baseNames.get(i) + "*" + baseNames.get(j));
            }
        }
        return names;
    }
}
