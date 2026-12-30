package com.grindbandit.bandits.slate;

/**
 * Off-policy evaluation utilities for ranked slates including PseudoInverse (PI)
 * estimator, Independent IPS (IIPS), and NDCG ranking quality metric.
 */
public final class SlateEvaluator {

    private SlateEvaluator() {}

    public static double ndcgAtK(double[] relevances, int[] ranking, int k) {
        int limit = Math.min(k, ranking.length);
        double dcg = 0.0;
        for (int pos = 0; pos < limit; pos++) {
            double rel = relevances[ranking[pos]];
            dcg += (Math.pow(2.0, rel) - 1.0) / (Math.log(pos + 2.0) / Math.log(2.0));
        }
        double[] ideal = relevances.clone();
        java.util.Arrays.sort(ideal);
        double idcg = 0.0;
        int idealLimit = Math.min(k, ideal.length);
        for (int pos = 0; pos < idealLimit; pos++) {
            double rel = ideal[ideal.length - 1 - pos];
            idcg += (Math.pow(2.0, rel) - 1.0) / (Math.log(pos + 2.0) / Math.log(2.0));
        }
        return idcg > 0.0 ? dcg / idcg : 0.0;
    }

    public static double independentIps(
            double[][] loggingSlotProbs,
            double[][] targetSlotProbs,
            int[][] loggedSlates,
            double[] rewards) {
        int n = rewards.length;
        double total = 0.0;
        for (int i = 0; i < n; i++) {
            double weightSum = 0.0;
            int k = loggedSlates[i].length;
            for (int pos = 0; pos < k; pos++) {
                double p0 = Math.max(1e-12, loggingSlotProbs[i][pos]);
                double p1 = targetSlotProbs[i][pos];
                weightSum += p1 / p0;
            }
            total += rewards[i] * (weightSum / Math.max(1, k));
        }
        return n > 0 ? total / n : 0.0;
    }

    public static double clippedSlateIps(
            double[] loggingSlateProbs,
            double[] targetSlateProbs,
            double[] rewards,
            double maxWeight) {
        int n = rewards.length;
        double total = 0.0;
        for (int i = 0; i < n; i++) {
            double w = targetSlateProbs[i] / Math.max(1e-12, loggingSlateProbs[i]);
            if (w > maxWeight) w = maxWeight;
            total += w * rewards[i];
        }
        return n > 0 ? total / n : 0.0;
    }

    public static double reciprocalRank(int[] ranking, boolean[] isRelevant) {
        for (int pos = 0; pos < ranking.length; pos++) {
            if (isRelevant[ranking[pos]]) {
                return 1.0 / (pos + 1.0);
            }
        }
        return 0.0;
    }
}
