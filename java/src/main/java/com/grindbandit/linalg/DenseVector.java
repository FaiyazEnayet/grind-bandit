package com.grindbandit.linalg;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import java.util.Arrays;

/**
 * Immutable dense double vector supporting common linear algebra operations.
 */
public final class DenseVector {

    private final double[] data;

    private DenseVector(double[] data) {
        this.data = data;
    }

    public static DenseVector of(double... values) {
        MathGuards.requireNonEmpty(values, "values");
        MathGuards.requireFiniteVector(values, "values");
        return new DenseVector(values.clone());
    }

    public static DenseVector wrapCopy(double[] values) {
        return of(values);
    }

    public static DenseVector zeros(int size) {
        MathGuards.requirePositiveInt(size, "size");
        return new DenseVector(new double[size]);
    }

    public static DenseVector ones(int size) {
        MathGuards.requirePositiveInt(size, "size");
        double[] d = new double[size];
        Arrays.fill(d, 1.0);
        return new DenseVector(d);
    }

    public static DenseVector basis(int size, int index) {
        MathGuards.requirePositiveInt(size, "size");
        if (index < 0 || index >= size) {
            throw new IndexOutOfBoundsException("index=" + index + " size=" + size);
        }
        double[] d = new double[size];
        d[index] = 1.0;
        return new DenseVector(d);
    }

    public int size() {
        return data.length;
    }

    public double get(int index) {
        return data[index];
    }

    public double[] toArray() {
        return data.clone();
    }

    public DenseVector add(DenseVector other) {
        checkSize(other);
        return new DenseVector(VectorOps.add(data, other.data));
    }

    public DenseVector sub(DenseVector other) {
        checkSize(other);
        return new DenseVector(VectorOps.sub(data, other.data));
    }

    public DenseVector scale(double factor) {
        MathGuards.requireFinite(factor, "factor");
        return new DenseVector(VectorOps.scale(data, factor));
    }

    public DenseVector hadamard(DenseVector other) {
        checkSize(other);
        return new DenseVector(VectorOps.elementwiseMul(data, other.data));
    }

    public double dot(DenseVector other) {
        checkSize(other);
        return VectorOps.dotKahan(data, other.data);
    }

    public double norm1() {
        return VectorOps.norm1(data);
    }

    public double norm2() {
        return VectorOps.norm2(data);
    }

    public double normInf() {
        return VectorOps.normInf(data);
    }

    public double sum() {
        return VectorOps.sumKahan(data);
    }

    public double mean() {
        return sum() / data.length;
    }

    public double cosineSimilarity(DenseVector other) {
        checkSize(other);
        double denom = norm2() * other.norm2();
        if (denom <= 1e-18) {
            return 0.0;
        }
        return MathGuards.clamp(dot(other) / denom, -1.0, 1.0);
    }

    public DenseVector normalize() {
        return new DenseVector(VectorOps.normalize(data));
    }

    public DenseVector clamp(double lo, double hi) {
        return new DenseVector(VectorOps.elementwiseClamp(data, lo, hi));
    }

    public DenseMatrix outer(DenseVector other) {
        return DenseMatrix.fromArray(VectorOps.outer(data, other.data));
    }

    public DenseVector slice(int from, int to) {
        if (from < 0 || to > data.length || from >= to) {
            throw new IllegalArgumentException("Invalid slice [" + from + ", " + to + ")");
        }
        return new DenseVector(Arrays.copyOfRange(data, from, to));
    }

    public DenseVector concat(DenseVector other) {
        double[] out = new double[data.length + other.data.length];
        System.arraycopy(data, 0, out, 0, data.length);
        System.arraycopy(other.data, 0, out, data.length, other.data.length);
        return new DenseVector(out);
    }

    public int argmax() {
        return VectorOps.argmax(data);
    }

    public int argmin() {
        return VectorOps.argmin(data);
    }

    public boolean approxEquals(DenseVector other, double tol) {
        if (data.length != other.data.length) {
            return false;
        }
        for (int i = 0; i < data.length; i++) {
            if (Math.abs(data[i] - other.data[i]) > tol) {
                return false;
            }
        }
        return true;
    }

    private void checkSize(DenseVector other) {
        if (data.length != other.data.length) {
            throw new IllegalArgumentException("Vector dimension mismatch: " + data.length + " vs " + other.data.length);
        }
    }

    @Override
    public String toString() {
        return "DenseVector" + Arrays.toString(data);
    }
}
