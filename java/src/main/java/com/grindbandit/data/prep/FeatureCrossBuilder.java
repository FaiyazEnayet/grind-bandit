package com.grindbandit.data.prep;

/**
 * Expands dense context vectors with pairwise multiplicative interaction terms
 * and optional bias intercept for polynomial contextual bandit policies.
 */
public final class FeatureCrossBuilder {

    private final boolean includeBias;
    private final boolean includeSquares;

    public FeatureCrossBuilder(boolean includeBias, boolean includeSquares) {
        this.includeBias = includeBias;
        this.includeSquares = includeSquares;
    }

    public int outputDimension(int inputDim) {
        int d = inputDim;
        if (includeBias) d += 1;
        if (includeSquares) d += inputDim;
        d += (inputDim * (inputDim - 1)) / 2;
        return d;
    }

    public double[] transform(double[] x) {
        int inputDim = x.length;
        double[] out = new double[outputDimension(inputDim)];
        int idx = 0;
        if (includeBias) out[idx++] = 1.0;
        for (double v : x) out[idx++] = v;
        if (includeSquares) {
            for (double v : x) out[idx++] = v * v;
        }
        for (int i = 0; i < inputDim; i++) {
            for (int j = i + 1; j < inputDim; j++) {
                out[idx++] = x[i] * x[j];
            }
        }
        return out;
    }

    public double[][] transformBatch(double[][] matrix) {
        double[][] out = new double[matrix.length][];
        for (int i = 0; i < matrix.length; i++) {
            out[i] = transform(matrix[i]);
        }
        return out;
    }
}
