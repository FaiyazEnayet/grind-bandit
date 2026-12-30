package com.grindbandit.calibration.bins;

import java.util.Arrays;

/**
 * Equal-frequency (quantile-binned) reliability diagram and Adaptive Calibration
 * Error (ACE) calculator complementing equal-width ECE binning.
 */
public final class AdaptiveReliabilityBins {

    public static final class Bin {
        public final int count;
        public final double meanPred;
        public final double meanLabel;
        public final double lowerEdge;
        public final double upperEdge;

        public Bin(int count, double meanPred, double meanLabel, double lowerEdge, double upperEdge) {
            this.count = count;
            this.meanPred = meanPred;
            this.meanLabel = meanLabel;
            this.lowerEdge = lowerEdge;
            this.upperEdge = upperEdge;
        }

        public double gap() { return Math.abs(meanPred - meanLabel); }
    }

    public static final class Summary {
        public final Bin[] bins;
        public final double adaptiveEce;
        public final double maxGap;

        public Summary(Bin[] bins, double adaptiveEce, double maxGap) {
            this.bins = bins;
            this.adaptiveEce = adaptiveEce;
            this.maxGap = maxGap;
        }
    }

    private AdaptiveReliabilityBins() {}

    public static Summary compute(double[] probs, double[] labels, int numBins) {
        int n = probs.length;
        int m = Math.max(1, Math.min(numBins, n));
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        Arrays.sort(order, (i, j) -> Double.compare(probs[i], probs[j]));

        Bin[] bins = new Bin[m];
        double ace = 0.0;
        double maxGap = 0.0;
        for (int b = 0; b < m; b++) {
            int start = (b * n) / m;
            int end = ((b + 1) * n) / m;
            int cnt = end - start;
            double sp = 0.0;
            double sy = 0.0;
            double lo = probs[order[start]];
            double hi = probs[order[end - 1]];
            for (int i = start; i < end; i++) {
                int idx = order[i];
                sp += probs[idx];
                sy += labels[idx];
            }
            Bin bin = new Bin(cnt, sp / cnt, sy / cnt, lo, hi);
            bins[b] = bin;
            double gap = bin.gap();
            ace += ((double) cnt / n) * gap;
            if (gap > maxGap) maxGap = gap;
        }
        return new Summary(bins, ace, maxGap);
    }
}
