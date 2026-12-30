package com.grindbandit.policy.audit;

/**
 * Evaluates the bias-variance trade-off of importance-weight clipping caps
 * across a logarithmic grid, reporting ESS, clipping fraction, and mean weight.
 */
public final class PropensityClipAnalyzer {

    public static final class CapRow {
        public final double cap;
        public final double clippedFraction;
        public final double meanWeight;
        public final double kishEss;
        public final double ipsEstimate;

        public CapRow(double cap, double clippedFraction, double meanWeight, double kishEss, double ipsEstimate) {
            this.cap = cap;
            this.clippedFraction = clippedFraction;
            this.meanWeight = meanWeight;
            this.kishEss = kishEss;
            this.ipsEstimate = ipsEstimate;
        }
    }

    private PropensityClipAnalyzer() {}

    public static CapRow[] analyze(double[] rawWeights, double[] rewards, double[] caps) {
        int n = rawWeights.length;
        CapRow[] rows = new CapRow[caps.length];
        for (int c = 0; c < caps.length; c++) {
            double cap = caps[c];
            int clipped = 0;
            double sumW = 0.0;
            double sumW2 = 0.0;
            double sumWR = 0.0;
            for (int i = 0; i < n; i++) {
                double w = rawWeights[i];
                if (w > cap) {
                    w = cap;
                    clipped++;
                }
                sumW += w;
                sumW2 += w * w;
                sumWR += w * rewards[i];
            }
            double ess = sumW2 <= 1e-15 ? 0.0 : (sumW * sumW) / sumW2;
            rows[c] = new CapRow(cap, (double) clipped / n, sumW / n, ess, sumWR / n);
        }
        return rows;
    }
}
