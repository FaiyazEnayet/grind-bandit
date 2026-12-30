package com.grindbandit.ope.advanced;

/**
 * Selects IPS clipping thresholds by balancing empirical truncation bias
 * upper bounds against importance-weighted variance (Su et al., 2020 style).
 */
public final class OptimalClipSelector {

    public static final class ClipCandidate {
        public final double clipCap;
        public final double clippedIps;
        public final double stdError;
        public final double clippedFraction;
        public final double mseProxy;

        public ClipCandidate(
                double clipCap, double clippedIps, double stdError,
                double clippedFraction, double mseProxy) {
            this.clipCap = clipCap;
            this.clippedIps = clippedIps;
            this.stdError = stdError;
            this.clippedFraction = clippedFraction;
            this.mseProxy = mseProxy;
        }
    }

    private OptimalClipSelector() {}

    public static ClipCandidate selectBest(
            double[] rewards, double[] targetProbs, double[] loggingProbs, double[] capGrid) {
        int n = rewards.length;
        ClipCandidate best = null;

        for (double cap : capGrid) {
            double[] contrib = new double[n];
            int clipped = 0;
            double sum = 0.0;
            for (int i = 0; i < n; i++) {
                double w = targetProbs[i] / Math.max(1e-12, loggingProbs[i]);
                if (w > cap) {
                    w = cap;
                    clipped++;
                }
                contrib[i] = w * rewards[i];
                sum += contrib[i];
            }
            double mean = sum / Math.max(1, n);
            double var = 0.0;
            if (n > 1) {
                for (double c : contrib) {
                    double d = c - mean;
                    var += d * d;
                }
                var /= (n - 1);
            }
            double se = n > 0 ? Math.sqrt(var / n) : 0.0;
            double frac = n > 0 ? (double) clipped / n : 0.0;
            double bias = frac;
            double mse = bias * bias + se * se;
            ClipCandidate cand = new ClipCandidate(cap, mean, se, frac, mse);
            if (best == null || cand.mseProxy < best.mseProxy) {
                best = cand;
            }
        }
        return best;
    }
}
