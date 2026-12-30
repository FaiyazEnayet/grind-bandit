package com.grindbandit.features;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.function.ToDoubleFunction;

/**
 * Computes univariate correlation, standardized linear coefficient, and
 * permutation-based feature importance rankings.
 */
public final class FeatureImportance {

    public record ImportanceEntry(
            String featureName,
            int featureIndex,
            double score,
            double normalizedShare) {
    }

    private FeatureImportance() {
    }

    public static List<ImportanceEntry> fromLinearWeights(double[] weights, List<String> names) {
        MathGuards.requireNonEmpty(weights, "weights");
        if (weights.length != names.size()) {
            throw new IllegalArgumentException("weights and names length mismatch");
        }
        double[] abs = new double[weights.length];
        double total = 0.0;
        for (int i = 0; i < weights.length; i++) {
            abs[i] = Math.abs(MathGuards.requireFinite(weights[i], "weights[" + i + "]"));
            total += abs[i];
        }
        return rankEntries(abs, names, total);
    }

    public static List<ImportanceEntry> univariateCorrelation(double[][] x, double[] y, List<String> names) {
        MathGuards.requireNonNull(x, "x");
        MathGuards.requireNonEmpty(y, "y");
        if (x.length != y.length) {
            throw new IllegalArgumentException("Row count mismatch between x and y");
        }
        int cols = x[0].length;
        if (names.size() != cols) {
            throw new IllegalArgumentException("names length mismatch");
        }
        double[] scores = new double[cols];
        double total = 0.0;
        for (int c = 0; c < cols; c++) {
            double[] col = new double[x.length];
            for (int r = 0; r < x.length; r++) {
                col[r] = x[r][c];
            }
            double corr = DescriptiveStats.pearsonCorrelation(col, y);
            scores[c] = Double.isFinite(corr) ? Math.abs(corr) : 0.0;
            total += scores[c];
        }
        return rankEntries(scores, names, total);
    }

    /**
     * Permutation importance measured by mean increase in loss when shuffling each column.
     */
    public static List<ImportanceEntry> permutationImportance(
            double[][] x,
            List<String> names,
            ToDoubleFunction<double[][]> lossFn,
            int repeats,
            long seed) {
        MathGuards.requireNonNull(x, "x");
        MathGuards.requireNonNull(lossFn, "lossFn");
        MathGuards.requirePositiveInt(repeats, "repeats");
        int rows = x.length;
        int cols = x[0].length;
        double baseline = lossFn.applyAsDouble(x);
        DeterministicRng rng = new DeterministicRng(seed);
        double[] deltas = new double[cols];
        double totalPos = 0.0;

        double[][] scratch = new double[rows][];
        for (int r = 0; r < rows; r++) {
            scratch[r] = VectorOps.copy(x[r]);
        }

        double[] savedCol = new double[rows];
        for (int c = 0; c < cols; c++) {
            for (int r = 0; r < rows; r++) {
                savedCol[r] = x[r][c];
            }
            double sumDelta = 0.0;
            for (int rep = 0; rep < repeats; rep++) {
                double[] perm = savedCol.clone();
                for (int i = rows - 1; i > 0; i--) {
                    int j = rng.nextInt(i + 1);
                    double tmp = perm[i];
                    perm[i] = perm[j];
                    perm[j] = tmp;
                }
                for (int r = 0; r < rows; r++) {
                    scratch[r][c] = perm[r];
                }
                sumDelta += (lossFn.applyAsDouble(scratch) - baseline);
            }
            for (int r = 0; r < rows; r++) {
                scratch[r][c] = savedCol[r];
            }
            deltas[c] = sumDelta / repeats;
            totalPos += Math.max(0.0, deltas[c]);
        }
        return rankEntries(deltas, names, totalPos);
    }

    private static List<ImportanceEntry> rankEntries(double[] scores, List<String> names, double total) {
        List<ImportanceEntry> entries = new ArrayList<>(scores.length);
        for (int i = 0; i < scores.length; i++) {
            double share = total > 1e-18 ? Math.max(0.0, scores[i]) / total : 0.0;
            entries.add(new ImportanceEntry(names.get(i), i, scores[i], share));
        }
        entries.sort(Comparator.comparingDouble(ImportanceEntry::score).reversed()
                .thenComparingInt(ImportanceEntry::featureIndex));
        return entries;
    }
}
