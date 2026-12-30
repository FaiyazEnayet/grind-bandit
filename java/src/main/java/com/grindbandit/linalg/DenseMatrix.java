package com.grindbandit.linalg;

import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.MatrixOps;

/**
 * Immutable dense double matrix with arithmetic, slicing, norms, and linear solvers.
 */
public final class DenseMatrix {

    private final double[][] data;
    private final int rows;
    private final int cols;

    private DenseMatrix(double[][] data) {
        this.data = data;
        this.rows = data.length;
        this.cols = data[0].length;
    }

    public static DenseMatrix fromArray(double[][] values) {
        MatrixOps.requireRectangular(values, "values");
        if (!MatrixOps.allFinite(values)) {
            throw new IllegalArgumentException("Matrix contains non-finite values");
        }
        return new DenseMatrix(MatrixOps.copy(values));
    }

    public static DenseMatrix zeros(int rows, int cols) {
        MathGuards.requirePositiveInt(rows, "rows");
        MathGuards.requirePositiveInt(cols, "cols");
        return new DenseMatrix(MatrixOps.zeros(rows, cols));
    }

    public static DenseMatrix identity(int n) {
        MathGuards.requirePositiveInt(n, "n");
        return new DenseMatrix(MatrixOps.identity(n));
    }

    public static DenseMatrix diagonal(double[] diag) {
        MathGuards.requireNonEmpty(diag, "diag");
        MathGuards.requireFiniteVector(diag, "diag");
        int n = diag.length;
        double[][] m = new double[n][n];
        for (int i = 0; i < n; i++) {
            m[i][i] = diag[i];
        }
        return new DenseMatrix(m);
    }

    public int rows() {
        return rows;
    }

    public int cols() {
        return cols;
    }

    public double get(int r, int c) {
        return data[r][c];
    }

    public double[][] toArray() {
        return MatrixOps.copy(data);
    }

    public DenseVector row(int r) {
        return DenseVector.of(data[r]);
    }

    public DenseVector column(int c) {
        double[] col = new double[rows];
        for (int r = 0; r < rows; r++) {
            col[r] = data[r][c];
        }
        return DenseVector.of(col);
    }

    public DenseMatrix add(DenseMatrix other) {
        checkShape(other);
        return new DenseMatrix(MatrixOps.add(data, other.data));
    }

    public DenseMatrix sub(DenseMatrix other) {
        checkShape(other);
        return new DenseMatrix(MatrixOps.sub(data, other.data));
    }

    public DenseMatrix scale(double factor) {
        MathGuards.requireFinite(factor, "factor");
        return new DenseMatrix(MatrixOps.scale(data, factor));
    }

    public DenseMatrix transpose() {
        return new DenseMatrix(MatrixOps.transpose(data));
    }

    public DenseMatrix multiply(DenseMatrix other) {
        if (cols != other.rows) {
            throw new IllegalArgumentException(
                    "Shape mismatch for matmul: (" + rows + "x" + cols + ") * (" + other.rows + "x" + other.cols + ")");
        }
        return new DenseMatrix(MatrixOps.matMul(data, other.data));
    }

    public DenseVector multiply(DenseVector v) {
        if (cols != v.size()) {
            throw new IllegalArgumentException("Shape mismatch: cols=" + cols + " vector=" + v.size());
        }
        return DenseVector.of(MatrixOps.matVec(data, v.toArray()));
    }

    public DenseMatrix symmetrize() {
        return new DenseMatrix(MatrixOps.symmetrize(data));
    }

    public double trace() {
        return MatrixOps.trace(data);
    }

    public double frobeniusNorm() {
        return MatrixOps.frobeniusNorm(data);
    }

    public boolean isSquare() {
        return rows == cols;
    }

    public boolean isSymmetric(double tol) {
        return MatrixOps.isSymmetric(data, tol);
    }

    public DenseVector solve(DenseVector b) {
        if (!isSquare() || b.size() != rows) {
            throw new IllegalArgumentException("Matrix must be square matching RHS length");
        }
        return DenseVector.of(LinearSolver.solve(data, b.toArray()));
    }

    public DenseMatrix inverse() {
        if (!isSquare()) {
            throw new IllegalArgumentException("Matrix must be square to invert");
        }
        return new DenseMatrix(LinearSolver.inverse(data));
    }

    public DenseVector columnMeans() {
        double[] means = new double[cols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                means[c] += data[r][c];
            }
        }
        for (int c = 0; c < cols; c++) {
            means[c] /= rows;
        }
        return DenseVector.of(means);
    }

    public DenseMatrix centerColumns() {
        DenseVector means = columnMeans();
        double[][] out = new double[rows][cols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                out[r][c] = data[r][c] - means.get(c);
            }
        }
        return new DenseMatrix(out);
    }

    public DenseMatrix covarianceMatrix() {
        if (rows < 2) {
            throw new IllegalArgumentException("Need at least 2 rows for sample covariance");
        }
        DenseMatrix centered = centerColumns();
        DenseMatrix cov = centered.transpose().multiply(centered).scale(1.0 / (rows - 1.0));
        return cov.symmetrize();
    }

    private void checkShape(DenseMatrix other) {
        if (rows != other.rows || cols != other.cols) {
            throw new IllegalArgumentException(
                    "Shape mismatch: (" + rows + "x" + cols + ") vs (" + other.rows + "x" + other.cols + ")");
        }
    }
}
