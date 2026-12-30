package com.grindbandit.ope.advanced;

/**
 * Computes per-arm support coverage and pairwise action-probability overlap
 * diagnostics between logging and target policies.
 */
public final class ActionOverlapMatrix {

    public static final class OverlapSummary {
        public final double[] armCoverage;
        public final double[] armMeanRatio;
        public final double minSupportProb;
        public final int unsupportedCount;

        public OverlapSummary(
                double[] armCoverage, double[] armMeanRatio,
                double minSupportProb, int unsupportedCount) {
            this.armCoverage = armCoverage;
            this.armMeanRatio = armMeanRatio;
            this.minSupportProb = minSupportProb;
            this.unsupportedCount = unsupportedCount;
        }
    }

    private ActionOverlapMatrix() {}

    public static OverlapSummary analyze(
            double[][] loggingProbs, double[][] targetProbs, double supportThreshold) {
        int n = loggingProbs.length;
        int k = loggingProbs[0].length;
        double[] coverage = new double[k];
        double[] ratioSum = new double[k];
        double[] ratioCount = new double[k];
        double minSupport = 1.0;
        int unsupported = 0;

        for (int i = 0; i < n; i++) {
            for (int a = 0; a < k; a++) {
                double p0 = loggingProbs[i][a];
                double p1 = targetProbs[i][a];
                if (p1 > supportThreshold) {
                    if (p0 > supportThreshold) {
                        coverage[a] += 1.0;
                    } else {
                        unsupported++;
                    }
                    ratioSum[a] += p1 / Math.max(1e-12, p0);
                    ratioCount[a] += 1.0;
                    if (p0 < minSupport) minSupport = p0;
                }
            }
        }
        double[] meanRatio = new double[k];
        for (int a = 0; a < k; a++) {
            coverage[a] = ratioCount[a] > 0.0 ? coverage[a] / ratioCount[a] : 1.0;
            meanRatio[a] = ratioCount[a] > 0.0 ? ratioSum[a] / ratioCount[a] : 0.0;
        }
        return new OverlapSummary(coverage, meanRatio, minSupport, unsupported);
    }
}
