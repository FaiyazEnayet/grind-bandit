package com.grindbandit.portfolio;

/**
 * Computes maximum drawdown, drawdown duration, Calmar ratio, and Sharpe/Sortino
 * risk-adjusted performance metrics over cumulative reward series.
 */
public final class DrawdownAnalyzer {

    public static final class DrawdownMetrics {
        public final double maxDrawdown;
        public final int maxDrawdownDuration;
        public final int peakIndex;
        public final int troughIndex;

        public DrawdownMetrics(
                double maxDrawdown, int maxDrawdownDuration, int peakIndex, int troughIndex) {
            this.maxDrawdown = maxDrawdown;
            this.maxDrawdownDuration = maxDrawdownDuration;
            this.peakIndex = peakIndex;
            this.troughIndex = troughIndex;
        }
    }

    private DrawdownAnalyzer() {}

    public static DrawdownMetrics analyze(double[] equityCurve) {
        double peak = Double.NEGATIVE_INFINITY;
        int peakIdx = 0;
        double maxDd = 0.0;
        int bestPeak = 0;
        int bestTrough = 0;
        int curDuration = 0;
        int maxDuration = 0;

        for (int i = 0; i < equityCurve.length; i++) {
            double v = equityCurve[i];
            if (v >= peak) {
                peak = v;
                peakIdx = i;
                curDuration = 0;
            } else {
                curDuration++;
                double dd = peak > 0.0 ? (peak - v) / peak : (peak - v);
                if (dd > maxDd) {
                    maxDd = dd;
                    bestPeak = peakIdx;
                    bestTrough = i;
                }
                if (curDuration > maxDuration) {
                    maxDuration = curDuration;
                }
            }
        }
        return new DrawdownMetrics(maxDd, maxDuration, bestPeak, bestTrough);
    }

    public static double sharpeRatio(double[] returns, double riskFreeRate) {
        int n = returns.length;
        if (n < 2) return 0.0;
        double sum = 0.0;
        for (double r : returns) sum += (r - riskFreeRate);
        double mean = sum / n;
        double var = 0.0;
        for (double r : returns) {
            double d = (r - riskFreeRate) - mean;
            var += d * d;
        }
        double std = Math.sqrt(var / (n - 1));
        return std > 1e-12 ? mean / std : 0.0;
    }

    public static double sortinoRatio(double[] returns, double targetReturn) {
        int n = returns.length;
        if (n < 2) return 0.0;
        double sum = 0.0;
        double downSq = 0.0;
        for (double r : returns) {
            double excess = r - targetReturn;
            sum += excess;
            if (excess < 0.0) {
                downSq += excess * excess;
            }
        }
        double downDev = Math.sqrt(downSq / n);
        return downDev > 1e-12 ? (sum / n) / downDev : 0.0;
    }
}
