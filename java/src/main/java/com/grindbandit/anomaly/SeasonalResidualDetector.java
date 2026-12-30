package com.grindbandit.anomaly;

/**
 * Flags anomalies in periodic metrics by subtracting the seasonal slot mean
 * and scoring residuals against the global residual standard deviation.
 */
public final class SeasonalResidualDetector {

    private SeasonalResidualDetector() {}

    public static boolean[] detect(double[] series, int period, double zThreshold) {
        int n = series.length;
        int p = Math.max(1, period);
        double[] slotSum = new double[p];
        int[] slotCnt = new int[p];
        for (int i = 0; i < n; i++) {
            int s = i % p;
            slotSum[s] += series[i];
            slotCnt[s]++;
        }
        double[] slotMean = new double[p];
        for (int s = 0; s < p; s++) {
            slotMean[s] = slotCnt[s] == 0 ? 0.0 : slotSum[s] / slotCnt[s];
        }
        double[] residuals = new double[n];
        double rSum = 0.0;
        for (int i = 0; i < n; i++) {
            residuals[i] = series[i] - slotMean[i % p];
            rSum += residuals[i];
        }
        double rMean = n == 0 ? 0.0 : rSum / n;
        double ss = 0.0;
        for (double r : residuals) {
            double d = r - rMean;
            ss += d * d;
        }
        double std = n > 1 ? Math.sqrt(ss / (n - 1)) : 0.0;
        boolean[] flags = new boolean[n];
        if (std <= 1e-15) return flags;
        for (int i = 0; i < n; i++) {
            flags[i] = Math.abs(residuals[i] - rMean) / std > zThreshold;
        }
        return flags;
    }
}
