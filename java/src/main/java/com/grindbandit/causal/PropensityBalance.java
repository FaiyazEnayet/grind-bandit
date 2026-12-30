package com.grindbandit.causal;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.List;

/**
 * Covariate balance diagnostics (Standardized Mean Differences, variance ratios,
 * and weighted Love-plot tables) for verifying overlap before and after IPW.
 */
public final class PropensityBalance {

    public record FeatureBalance(
            String name,
            double treatedMean,
            double controlMean,
            double unweightedSmd,
            double weightedSmd,
            double varianceRatio,
            boolean balanced) {
    }

    private PropensityBalance() {
    }

    public static List<FeatureBalance> evaluate(
            double[][] x,
            double[] treatment,
            double[] weights,
            List<String> featureNames,
            double smdThreshold) {
        MathGuards.requireNonNull(x, "x");
        MathGuards.requireSameLength(treatment, weights, "treatment", "weights");
        MathGuards.requirePositive(smdThreshold, "smdThreshold");
        int n = x.length;
        int d = x[0].length;
        if (n != treatment.length || featureNames.size() != d) {
            throw new IllegalArgumentException("Dimension mismatch");
        }
        List<FeatureBalance> report = new ArrayList<>(d);
        for (int j = 0; j < d; j++) {
            double[] col = new double[n];
            for (int i = 0; i < n; i++) {
                col[i] = x[i][j];
            }
            double[] tVals = filterByGroup(col, treatment, 1.0);
            double[] cVals = filterByGroup(col, treatment, 0.0);
            double tMean = DescriptiveStats.mean(tVals);
            double cMean = DescriptiveStats.mean(cVals);
            double tVar = tVals.length > 1 ? DescriptiveStats.sampleVariance(tVals) : 0.0;
            double cVar = cVals.length > 1 ? DescriptiveStats.sampleVariance(cVals) : 0.0;
            double pooledSd = Math.sqrt(0.5 * (tVar + cVar));
            double unwSmd = pooledSd <= 1e-12 ? 0.0 : (tMean - cMean) / pooledSd;

            double wtMean = weightedMean(col, treatment, weights, 1.0);
            double wcMean = weightedMean(col, treatment, weights, 0.0);
            double wSmd = pooledSd <= 1e-12 ? 0.0 : (wtMean - wcMean) / pooledSd;
            double vRatio = cVar <= 1e-12 ? 1.0 : tVar / cVar;

            report.add(new FeatureBalance(
                    featureNames.get(j),
                    tMean,
                    cMean,
                    unwSmd,
                    wSmd,
                    vRatio,
                    Math.abs(wSmd) <= smdThreshold));
        }
        return report;
    }

    public static double maxAbsWeightedSmd(List<FeatureBalance> balance) {
        double max = 0.0;
        for (FeatureBalance b : balance) {
            max = Math.max(max, Math.abs(b.weightedSmd()));
        }
        return max;
    }

    private static double[] filterByGroup(double[] col, double[] treatment, double group) {
        int count = 0;
        for (double t : treatment) {
            if (t == group) {
                count++;
            }
        }
        if (count == 0) {
            throw new IllegalArgumentException("Empty treatment group: " + group);
        }
        double[] out = new double[count];
        int p = 0;
        for (int i = 0; i < col.length; i++) {
            if (treatment[i] == group) {
                out[p++] = col[i];
            }
        }
        return out;
    }

    private static double weightedMean(double[] col, double[] treatment, double[] weights, double group) {
        double sumW = 0.0;
        double sumWY = 0.0;
        for (int i = 0; i < col.length; i++) {
            if (treatment[i] == group) {
                double w = MathGuards.requireNonNegative(weights[i], "weights[" + i + "]");
                sumW += w;
                sumWY += w * col[i];
            }
        }
        return sumW <= 1e-12 ? 0.0 : sumWY / sumW;
    }
}
