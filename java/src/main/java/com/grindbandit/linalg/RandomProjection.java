package com.grindbandit.linalg;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;

/**
 * Johnson-Lindenstrauss Gaussian random projection for deterministic
 * dimensionality reduction preserving pairwise distances in expectation.
 */
public final class RandomProjection {

    private final int inputDim;
    private final int targetDim;
    private final double[][] projection; // [targetDim][inputDim]

    public RandomProjection(int inputDim, int targetDim, long seed) {
        this.inputDim = MathGuards.requirePositiveInt(inputDim, "inputDim");
        this.targetDim = MathGuards.requirePositiveInt(targetDim, "targetDim");
        DeterministicRng rng = new DeterministicRng(seed);
        double scale = 1.0 / Math.sqrt(targetDim);
        this.projection = new double[targetDim][inputDim];
        for (int r = 0; r < targetDim; r++) {
            for (int c = 0; c < inputDim; c++) {
                projection[r][c] = rng.nextGaussian() * scale;
            }
        }
    }

    public double[] transformRow(double[] row) {
        MathGuards.requireMatchingDimension(row, inputDim, "row");
        double[] out = new double[targetDim];
        for (int r = 0; r < targetDim; r++) {
            out[r] = VectorOps.dot(projection[r], row);
        }
        return out;
    }

    public double[][] transform(double[][] x) {
        MathGuards.requireNonNull(x, "x");
        double[][] out = new double[x.length][];
        for (int i = 0; i < x.length; i++) {
            out[i] = transformRow(x[i]);
        }
        return out;
    }

    public static int johnsonLindenstraussMinDim(int nSamples, double eps) {
        MathGuards.requireAtLeast(nSamples, 2, "nSamples");
        MathGuards.requireOpenInterval(eps, 0.0, 1.0, "eps");
        double denom = 0.5 * eps * eps - (eps * eps * eps) / 3.0;
        return Math.max(1, (int) Math.ceil(4.0 * Math.log(nSamples) / denom));
    }

    public int inputDim() {
        return inputDim;
    }

    public int targetDim() {
        return targetDim;
    }
}
