package com.grindbandit.calibration.bins;

/**
 * Murphy's three-term decomposition of the Brier score into reliability
 * (calibration error), resolution (sharpness), and irreducible uncertainty.
 */
public final class BrierDecomposition {

    public static final class Result {
        public final double brier;
        public final double reliability;
        public final double resolution;
        public final double uncertainty;

        public Result(double brier, double reliability, double resolution, double uncertainty) {
            this.brier = brier;
            this.reliability = reliability;
            this.resolution = resolution;
            this.uncertainty = uncertainty;
        }
    }

    private BrierDecomposition() {}

    public static Result decompose(double[] probs, double[] labels, int numBins) {
        int n = probs.length;
        int m = Math.max(1, numBins);
        double[] sumP = new double[m];
        double[] sumY = new double[m];
        int[] cnt = new int[m];
        double totalY = 0.0;
        double brier = 0.0;

        for (int i = 0; i < n; i++) {
            double p = Math.max(0.0, Math.min(1.0, probs[i]));
            double y = labels[i];
            int b = Math.min(m - 1, (int) (p * m));
            sumP[b] += p;
            sumY[b] += y;
            cnt[b]++;
            totalY += y;
            double d = p - y;
            brier += d * d;
        }
        brier /= n;
        double baseRate = totalY / n;
        double uncertainty = baseRate * (1.0 - baseRate);
        double reliability = 0.0;
        double resolution = 0.0;
        for (int b = 0; b < m; b++) {
            if (cnt[b] == 0) continue;
            double mp = sumP[b] / cnt[b];
            double my = sumY[b] / cnt[b];
            double w = (double) cnt[b] / n;
            reliability += w * (mp - my) * (mp - my);
            resolution += w * (my - baseRate) * (my - baseRate);
        }
        return new Result(brier, reliability, resolution, uncertainty);
    }
}
