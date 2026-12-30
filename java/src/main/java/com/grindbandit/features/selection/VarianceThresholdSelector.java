package com.grindbandit.features.selection;

import java.util.ArrayList;
import java.util.List;

/**
 * Selects feature columns whose sample variance exceeds a configured threshold,
 * removing near-constant context dimensions prior to bandit training.
 */
public final class VarianceThresholdSelector {

    private final double threshold;
    private int[] selectedIndices = new int[0];

    public VarianceThresholdSelector(double threshold) {
        this.threshold = Math.max(0.0, threshold);
    }

    public void fit(double[][] matrix) {
        int n = matrix.length;
        int d = matrix[0].length;
        List<Integer> keep = new ArrayList<>();
        for (int j = 0; j < d; j++) {
            double sum = 0.0;
            for (int i = 0; i < n; i++) sum += matrix[i][j];
            double mean = sum / n;
            double ss = 0.0;
            for (int i = 0; i < n; i++) {
                double diff = matrix[i][j] - mean;
                ss += diff * diff;
            }
            double var = n > 1 ? ss / (n - 1) : 0.0;
            if (var > threshold) keep.add(j);
        }
        selectedIndices = keep.stream().mapToInt(Integer::intValue).toArray();
    }

    public double[][] transform(double[][] matrix) {
        double[][] out = new double[matrix.length][selectedIndices.length];
        for (int i = 0; i < matrix.length; i++) {
            for (int k = 0; k < selectedIndices.length; k++) {
                out[i][k] = matrix[i][selectedIndices[k]];
            }
        }
        return out;
    }

    public int[] selectedIndices() { return selectedIndices.clone(); }
}
