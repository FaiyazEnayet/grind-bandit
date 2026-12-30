package com.grindbandit.robust;

import java.util.Random;

/**
 * RANSAC robust 1D linear model fitter isolating inliers from heavily
 * contaminated telemetry streams.
 */
public final class RansacLineFitter {

    public static final class RansacResult {
        public final double slope;
        public final double intercept;
        public final int inlierCount;
        public final boolean[] inlierMask;

        public RansacResult(double slope, double intercept, int inlierCount, boolean[] inlierMask) {
            this.slope = slope;
            this.intercept = intercept;
            this.inlierCount = inlierCount;
            this.inlierMask = inlierMask;
        }
    }

    private RansacLineFitter() {}

    public static RansacResult fit(
            double[] x, double[] y, double residualThreshold, int trials, long seed) {
        int n = x.length;
        if (n < 2 || y.length != n) {
            throw new IllegalArgumentException("Need at least 2 points");
        }
        Random rng = new Random(seed);
        double bestSlope = 0.0;
        double bestIntercept = 0.0;
        int bestInliers = -1;
        boolean[] bestMask = new boolean[n];

        for (int t = 0; t < trials; t++) {
            int i = rng.nextInt(n);
            int j = rng.nextInt(n);
            if (i == j || Math.abs(x[j] - x[i]) < 1e-12) continue;
            double slope = (y[j] - y[i]) / (x[j] - x[i]);
            double intercept = y[i] - slope * x[i];

            int count = 0;
            boolean[] mask = new boolean[n];
            for (int k = 0; k < n; k++) {
                double err = Math.abs(y[k] - (intercept + slope * x[k]));
                if (err <= residualThreshold) {
                    mask[k] = true;
                    count++;
                }
            }
            if (count > bestInliers) {
                bestInliers = count;
                bestSlope = slope;
                bestIntercept = intercept;
                bestMask = mask;
            }
        }
        return new RansacResult(bestSlope, bestIntercept, Math.max(0, bestInliers), bestMask);
    }
}
