package com.grindbandit.linalg;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.MatrixOps;

/**
 * Principal Component Analysis (PCA) dimensionality reducer backed by
 * symmetric eigendecomposition of the sample covariance matrix.
 */
public final class PcaReducer {

    private final int numComponents;
    private double[] mean;
    private double[][] components; // [numComponents][inputDim]
    private double[] explainedVariance;
    private double[] explainedVarianceRatio;
    private boolean fitted;

    public PcaReducer(int numComponents) {
        this.numComponents = MathGuards.requirePositiveInt(numComponents, "numComponents");
    }

    public PcaReducer fit(double[][] x) {
        DenseMatrix mat = DenseMatrix.fromArray(x);
        if (mat.rows() < 2) {
            throw new IllegalArgumentException("PCA requires at least 2 observations");
        }
        int d = mat.cols();
        if (numComponents > d) {
            throw new IllegalArgumentException("numComponents (" + numComponents + ") > featureDim (" + d + ")");
        }
        this.mean = mat.columnMeans().toArray();
        DenseMatrix cov = mat.covarianceMatrix();
        EigenDecomposition eig = new EigenDecomposition(cov.toArray());
        double[] evals = eig.eigenvalues();
        double[] ratios = eig.explainedVarianceRatio();
        double[][] evecs = eig.eigenvectors();

        this.components = new double[numComponents][d];
        this.explainedVariance = new double[numComponents];
        this.explainedVarianceRatio = new double[numComponents];
        for (int k = 0; k < numComponents; k++) {
            explainedVariance[k] = Math.max(0.0, evals[k]);
            explainedVarianceRatio[k] = ratios[k];
            for (int j = 0; j < d; j++) {
                components[k][j] = evecs[j][k];
            }
        }
        this.fitted = true;
        return this;
    }

    public double[] transformRow(double[] row) {
        ensureFitted();
        MathGuards.requireMatchingDimension(row, mean.length, "row");
        double[] centered = new double[row.length];
        for (int j = 0; j < row.length; j++) {
            centered[j] = row[j] - mean[j];
        }
        double[] z = new double[numComponents];
        for (int k = 0; k < numComponents; k++) {
            double dot = 0.0;
            for (int j = 0; j < row.length; j++) {
                dot += components[k][j] * centered[j];
            }
            z[k] = dot;
        }
        return z;
    }

    public double[][] transform(double[][] x) {
        ensureFitted();
        double[][] out = new double[x.length][];
        for (int r = 0; r < x.length; r++) {
            out[r] = transformRow(x[r]);
        }
        return out;
    }

    public double[] inverseTransformRow(double[] z) {
        ensureFitted();
        MathGuards.requireMatchingDimension(z, numComponents, "z");
        double[] rec = mean.clone();
        for (int k = 0; k < numComponents; k++) {
            for (int j = 0; j < mean.length; j++) {
                rec[j] += z[k] * components[k][j];
            }
        }
        return rec;
    }

    public double[] explainedVariance() {
        ensureFitted();
        return explainedVariance.clone();
    }

    public double[] explainedVarianceRatio() {
        ensureFitted();
        return explainedVarianceRatio.clone();
    }

    public double[][] components() {
        ensureFitted();
        return MatrixOps.copy(components);
    }

    private void ensureFitted() {
        if (!fitted) {
            throw new IllegalStateException("PcaReducer has not been fitted");
        }
    }
}
