package com.grindbandit.features;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.stats.HypothesisTests;
import com.grindbandit.stats.InformationTheory;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Monitors covariate drift between reference (training/logging) and target
 * (production/evaluation) feature matrices using PSI, KS statistic, and SMD.
 */
public final class FeatureDriftMonitor {

    public enum Severity {
        STABLE,
        MODERATE,
        HIGH
    }

    public record ColumnDrift(
            String featureName,
            double psi,
            double ksStatistic,
            double ksPValue,
            double standardizedMeanDiff,
            double refMean,
            double targetMean,
            Severity severity) {
    }

    private final int numBins;

    public FeatureDriftMonitor(int numBins) {
        this.numBins = MathGuards.requireAtLeast(numBins, 2, "numBins");
    }

    public List<ColumnDrift> compare(double[][] reference, double[][] target, List<String> names) {
        MathGuards.requireNonNull(reference, "reference");
        MathGuards.requireNonNull(target, "target");
        if (reference.length == 0 || target.length == 0) {
            throw new IllegalArgumentException("Both matrices must be non-empty");
        }
        int cols = reference[0].length;
        if (target[0].length != cols || names.size() != cols) {
            throw new IllegalArgumentException("Column count mismatch");
        }
        List<ColumnDrift> results = new ArrayList<>(cols);
        for (int c = 0; c < cols; c++) {
            double[] refCol = extractColumn(reference, c);
            double[] tgtCol = extractColumn(target, c);
            results.add(compareColumn(names.get(c), refCol, tgtCol));
        }
        return results;
    }

    public ColumnDrift compareColumn(String name, double[] refCol, double[] tgtCol) {
        MathGuards.requireNonEmpty(refCol, "refCol");
        MathGuards.requireNonEmpty(tgtCol, "tgtCol");
        double psi = computeQuantilePsi(refCol, tgtCol, numBins);
        HypothesisTests.TestResult ks = HypothesisTests.kolmogorovSmirnovTwoSample(refCol, tgtCol);
        double refMean = DescriptiveStats.mean(refCol);
        double tgtMean = DescriptiveStats.mean(tgtCol);
        double refVar = refCol.length > 1 ? DescriptiveStats.sampleVariance(refCol) : 0.0;
        double tgtVar = tgtCol.length > 1 ? DescriptiveStats.sampleVariance(tgtCol) : 0.0;
        double pooledSd = Math.sqrt(0.5 * (refVar + tgtVar));
        double smd = pooledSd <= 1e-12 ? 0.0 : (tgtMean - refMean) / pooledSd;
        Severity severity;
        if (psi >= 0.25 || Math.abs(smd) >= 0.5) {
            severity = Severity.HIGH;
        } else if (psi >= 0.10 || Math.abs(smd) >= 0.2) {
            severity = Severity.MODERATE;
        } else {
            severity = Severity.STABLE;
        }
        return new ColumnDrift(name, psi, ks.statistic(), ks.pValue(), smd, refMean, tgtMean, severity);
    }

    public static double computeQuantilePsi(double[] refCol, double[] tgtCol, int bins) {
        double[] sortedRef = refCol.clone();
        Arrays.sort(sortedRef);
        double[] edges = new double[bins + 1];
        edges[0] = Double.NEGATIVE_INFINITY;
        edges[bins] = Double.POSITIVE_INFINITY;
        for (int b = 1; b < bins; b++) {
            edges[b] = DescriptiveStats.percentileSorted(sortedRef, 100.0 * b / bins);
        }
        double[] refHist = histogramProps(refCol, edges);
        double[] tgtHist = histogramProps(tgtCol, edges);
        return InformationTheory.populationStabilityIndex(refHist, tgtHist);
    }

    private static double[] histogramProps(double[] values, double[] edges) {
        int bins = edges.length - 1;
        double[] counts = new double[bins];
        for (double v : values) {
            int b = bins - 1;
            for (int i = 0; i < bins; i++) {
                if (v <= edges[i + 1]) {
                    b = i;
                    break;
                }
            }
            counts[b] += 1.0;
        }
        for (int i = 0; i < bins; i++) {
            counts[i] /= values.length;
        }
        return counts;
    }

    private static double[] extractColumn(double[][] matrix, int col) {
        double[] out = new double[matrix.length];
        for (int r = 0; r < matrix.length; r++) {
            out[r] = MathGuards.requireFinite(matrix[r][col], "matrix[" + r + "][" + col + "]");
        }
        return out;
    }
}
