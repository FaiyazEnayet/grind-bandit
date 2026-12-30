package com.grindbandit.ope.advanced;

/**
 * Self-Normalized Doubly Robust (SNDR) estimator controlling variance under
 * skewed importance weights while preserving consistency when the reward model
 * is well-specified.
 */
public final class SelfNormalizedDrEstimator {

    public static final class SndrResult {
        public final double estimate;
        public final double weightSum;
        public final double kishEss;
        public final double dmBaseline;

        public SndrResult(double estimate, double weightSum, double kishEss, double dmBaseline) {
            this.estimate = estimate;
            this.weightSum = weightSum;
            this.kishEss = kishEss;
            this.dmBaseline = dmBaseline;
        }
    }

    private SelfNormalizedDrEstimator() {}

    public static SndrResult estimate(
            double[] rewards,
            double[] targetProbs,
            double[] loggingProbs,
            double[] predictedLogged,
            double[] predictedTargetValue,
            double maxWeight) {
        int n = rewards.length;
        double sumW = 0.0;
        double sumW2 = 0.0;
        double dmSum = 0.0;
        double residualNum = 0.0;

        for (int i = 0; i < n; i++) {
            double w = targetProbs[i] / Math.max(1e-12, loggingProbs[i]);
            if (maxWeight > 0.0 && w > maxWeight) {
                w = maxWeight;
            }
            sumW += w;
            sumW2 += w * w;
            dmSum += predictedTargetValue[i];
            residualNum += w * (rewards[i] - predictedLogged[i]);
        }
        double dm = n > 0 ? dmSum / n : 0.0;
        double corr = sumW > 1e-12 ? residualNum / sumW : 0.0;
        double ess = sumW2 > 1e-12 ? (sumW * sumW) / sumW2 : 0.0;
        return new SndrResult(dm + corr, sumW, ess, dm);
    }
}
