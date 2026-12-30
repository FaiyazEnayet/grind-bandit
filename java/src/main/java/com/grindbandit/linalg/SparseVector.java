package com.grindbandit.linalg;

import com.grindbandit.math.MathGuards;
import java.util.Arrays;

/**
 * Compressed sparse vector storing strictly sorted indices and non-zero values.
 */
public final class SparseVector {

    private final int dimension;
    private final int[] indices;
    private final double[] values;

    public SparseVector(int dimension, int[] indices, double[] values) {
        MathGuards.requirePositiveInt(dimension, "dimension");
        MathGuards.requireNonNull(indices, "indices");
        MathGuards.requireNonNull(values, "values");
        if (indices.length != values.length) {
            throw new IllegalArgumentException("indices and values length mismatch");
        }
        this.dimension = dimension;
        int prev = -1;
        for (int i = 0; i < indices.length; i++) {
            if (indices[i] < 0 || indices[i] >= dimension) {
                throw new IndexOutOfBoundsException("index=" + indices[i] + " dim=" + dimension);
            }
            if (indices[i] <= prev) {
                throw new IllegalArgumentException("indices must be strictly increasing");
            }
            MathGuards.requireFinite(values[i], "values[" + i + "]");
            prev = indices[i];
        }
        this.indices = indices.clone();
        this.values = values.clone();
    }

    public static SparseVector fromDense(double[] dense, double zeroTolerance) {
        MathGuards.requireNonEmpty(dense, "dense");
        MathGuards.requireNonNegative(zeroTolerance, "zeroTolerance");
        int nnz = 0;
        for (double v : dense) {
            if (Math.abs(v) > zeroTolerance) {
                nnz++;
            }
        }
        int[] idx = new int[nnz];
        double[] val = new double[nnz];
        int p = 0;
        for (int i = 0; i < dense.length; i++) {
            if (Math.abs(dense[i]) > zeroTolerance) {
                idx[p] = i;
                val[p] = dense[i];
                p++;
            }
        }
        return new SparseVector(dense.length, idx, val);
    }

    public int dimension() {
        return dimension;
    }

    public int nnz() {
        return indices.length;
    }

    public double density() {
        return (double) indices.length / dimension;
    }

    public double get(int index) {
        if (index < 0 || index >= dimension) {
            throw new IndexOutOfBoundsException("index=" + index + " dim=" + dimension);
        }
        int pos = Arrays.binarySearch(indices, index);
        return pos >= 0 ? values[pos] : 0.0;
    }

    public double dot(SparseVector other) {
        if (dimension != other.dimension) {
            throw new IllegalArgumentException("Dimension mismatch");
        }
        int i = 0;
        int j = 0;
        double sum = 0.0;
        while (i < indices.length && j < other.indices.length) {
            if (indices[i] == other.indices[j]) {
                sum += values[i++] * other.values[j++];
            } else if (indices[i] < other.indices[j]) {
                i++;
            } else {
                j++;
            }
        }
        return sum;
    }

    public double dot(double[] dense) {
        MathGuards.requireMatchingDimension(dense, dimension, "dense");
        double sum = 0.0;
        for (int i = 0; i < indices.length; i++) {
            sum += values[i] * dense[indices[i]];
        }
        return sum;
    }

    public double norm2() {
        double sum = 0.0;
        for (double v : values) {
            sum += v * v;
        }
        return Math.sqrt(sum);
    }

    public double norm1() {
        double sum = 0.0;
        for (double v : values) {
            sum += Math.abs(v);
        }
        return sum;
    }

    public double[] toDense() {
        double[] out = new double[dimension];
        for (int i = 0; i < indices.length; i++) {
            out[indices[i]] = values[i];
        }
        return out;
    }

    public int[] indices() {
        return indices.clone();
    }

    public double[] values() {
        return values.clone();
    }
}
