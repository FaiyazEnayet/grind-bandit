package com.grindbandit.linalg;

import com.grindbandit.math.MathGuards;

/**
 * Compressed Sparse Row (CSR) matrix supporting fast sparse matrix-vector products
 * and Frobenius norm calculation.
 */
public final class SparseMatrix {

    private final int rows;
    private final int cols;
    private final int[] rowPtr;
    private final int[] colIdx;
    private final double[] values;

    public SparseMatrix(int rows, int cols, int[] rowPtr, int[] colIdx, double[] values) {
        MathGuards.requirePositiveInt(rows, "rows");
        MathGuards.requirePositiveInt(cols, "cols");
        if (rowPtr.length != rows + 1) {
            throw new IllegalArgumentException("rowPtr must have length rows + 1");
        }
        if (colIdx.length != values.length) {
            throw new IllegalArgumentException("colIdx and values must have same length");
        }
        this.rows = rows;
        this.cols = cols;
        this.rowPtr = rowPtr.clone();
        this.colIdx = colIdx.clone();
        this.values = values.clone();
    }

    public static SparseMatrix fromDense(double[][] dense, double zeroTol) {
        MathGuards.requireNonNull(dense, "dense");
        int rows = dense.length;
        int cols = dense[0].length;
        int nnz = 0;
        for (double[] row : dense) {
            for (double v : row) {
                if (Math.abs(v) > zeroTol) {
                    nnz++;
                }
            }
        }
        int[] rp = new int[rows + 1];
        int[] ci = new int[nnz];
        double[] val = new double[nnz];
        int p = 0;
        for (int r = 0; r < rows; r++) {
            rp[r] = p;
            for (int c = 0; c < cols; c++) {
                if (Math.abs(dense[r][c]) > zeroTol) {
                    ci[p] = c;
                    val[p] = dense[r][c];
                    p++;
                }
            }
        }
        rp[rows] = p;
        return new SparseMatrix(rows, cols, rp, ci, val);
    }

    public int rows() {
        return rows;
    }

    public int cols() {
        return cols;
    }

    public int nnz() {
        return values.length;
    }

    public double density() {
        return (double) values.length / ((long) rows * cols);
    }

    public double[] multiply(double[] x) {
        MathGuards.requireMatchingDimension(x, cols, "x");
        double[] out = new double[rows];
        for (int r = 0; r < rows; r++) {
            double sum = 0.0;
            for (int k = rowPtr[r]; k < rowPtr[r + 1]; k++) {
                sum += values[k] * x[colIdx[k]];
            }
            out[r] = sum;
        }
        return out;
    }

    public double[] transposeMultiply(double[] y) {
        MathGuards.requireMatchingDimension(y, rows, "y");
        double[] out = new double[cols];
        for (int r = 0; r < rows; r++) {
            double yr = y[r];
            for (int k = rowPtr[r]; k < rowPtr[r + 1]; k++) {
                out[colIdx[k]] += values[k] * yr;
            }
        }
        return out;
    }

    public double frobeniusNorm() {
        double sum = 0.0;
        for (double v : values) {
            sum += v * v;
        }
        return Math.sqrt(sum);
    }

    public double[][] toDense() {
        double[][] out = new double[rows][cols];
        for (int r = 0; r < rows; r++) {
            for (int k = rowPtr[r]; k < rowPtr[r + 1]; k++) {
                out[r][colIdx[k]] = values[k];
            }
        }
        return out;
    }
}
