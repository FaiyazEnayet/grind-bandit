package com.grindbandit.evaluation.ext;

/**
 * Analyzes instantaneous and cumulative bandit regret curves, computing growth
 * slope, area under regret curve, and convergence diagnostics.
 */
public final class RegretCurveAnalyzer {

    public static final class Summary {
        public final double totalRegret;
        public final double finalMeanRegret;
        public final double logSlope;
        public final double peakInstantRegret;
        public final double[] cumulative;

        public Summary(double totalRegret, double finalMeanRegret, double logSlope,
                       double peakInstantRegret, double[] cumulative) {
            this.totalRegret = totalRegret;
            this.finalMeanRegret = finalMeanRegret;
            this.logSlope = logSlope;
            this.peakInstantRegret = peakInstantRegret;
            this.cumulative = cumulative;
        }
    }

    private RegretCurveAnalyzer() {}

    public static Summary analyze(double[] optimalRewards, double[] actualRewards) {
        int n = Math.min(optimalRewards.length, actualRewards.length);
        if (n == 0) {
            return new Summary(0.0, 0.0, 0.0, 0.0, new double[0]);
        }
        double[] cum = new double[n];
        double total = 0.0;
        double peak = 0.0;
        for (int i = 0; i < n; i++) {
            double inst = Math.max(0.0, optimalRewards[i] - actualRewards[i]);
            total += inst;
            cum[i] = total;
            if (inst > peak) peak = inst;
        }
        double slope = estimateLogLogSlope(cum);
        return new Summary(total, total / n, slope, peak, cum);
    }

    private static double estimateLogLogSlope(double[] cum) {
        int n = cum.length;
        if (n < 4) return 0.0;
        int start = Math.max(1, n / 4);
        double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        int count = 0;
        for (int i = start; i < n; i++) {
            if (cum[i] <= 1e-12) continue;
            double x = Math.log(i + 1.0);
            double y = Math.log(cum[i]);
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
            count++;
        }
        if (count < 2) return 0.0;
        double denom = count * sxx - sx * sx;
        return Math.abs(denom) <= 1e-15 ? 0.0 : (count * sxy - sx * sy) / denom;
    }
}
