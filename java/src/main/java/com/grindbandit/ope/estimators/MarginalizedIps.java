package com.grindbandit.ope.estimators;

/**
 * Marginalized Importance Sampling (MIPS) estimator operating over an action-embedding
 * or cluster space to reduce variance when action spaces are large.
 */
public final class MarginalizedIps {

    public static final class Result {
        public final double estimate;
        public final double selfNormalized;
        public final double effectiveSampleSize;
        public final double maxWeight;

        public Result(double estimate, double selfNormalized, double effectiveSampleSize, double maxWeight) {
            this.estimate = estimate;
            this.selfNormalized = selfNormalized;
            this.effectiveSampleSize = effectiveSampleSize;
            this.maxWeight = maxWeight;
        }
    }

    private MarginalizedIps() {}

    /**
     * Computes MIPS given the logged embedding/cluster IDs and per-cluster target/behavior probabilities.
     */
    public static Result estimate(int[] clusters, double[] rewards,
                                  double[][] behaviorClusterProbs,
                                  double[][] targetClusterProbs,
                                  double weightCap) {
        int n = rewards.length;
        if (n == 0 || clusters.length != n) {
            throw new IllegalArgumentException("Non-empty matching arrays required");
        }
        double sumW = 0.0;
        double sumW2 = 0.0;
        double sumWR = 0.0;
        double maxW = 0.0;

        for (int i = 0; i < n; i++) {
            int c = clusters[i];
            double pb = Math.max(1e-12, behaviorClusterProbs[i][c]);
            double pt = targetClusterProbs[i][c];
            double w = pt / pb;
            if (weightCap > 0.0 && w > weightCap) w = weightCap;
            sumW += w;
            sumW2 += w * w;
            sumWR += w * rewards[i];
            if (w > maxW) maxW = w;
        }
        double mips = sumWR / n;
        double snmips = sumW <= 1e-15 ? 0.0 : sumWR / sumW;
        double ess = sumW2 <= 1e-15 ? 0.0 : (sumW * sumW) / sumW2;
        return new Result(mips, snmips, ess, maxW);
    }
}
