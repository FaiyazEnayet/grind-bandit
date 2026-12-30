package com.grindbandit.metrics.ranking;

/**
 * Mean Reciprocal Rank (MRR) and hit-rate@k metrics for evaluating top-ranked
 * recommendations and bandit slate ordering quality.
 */
public final class MeanReciprocalRank {

    private MeanReciprocalRank() {}

    public static double reciprocalRank(boolean[] relevant) {
        for (int i = 0; i < relevant.length; i++) {
            if (relevant[i]) return 1.0 / (i + 1.0);
        }
        return 0.0;
    }

    public static double mrr(boolean[][] queries) {
        if (queries == null || queries.length == 0) return 0.0;
        double sum = 0.0;
        for (boolean[] q : queries) sum += reciprocalRank(q);
        return sum / queries.length;
    }

    public static double hitRateAtK(boolean[][] queries, int k) {
        if (queries == null || queries.length == 0) return 0.0;
        int hits = 0;
        for (boolean[] q : queries) {
            int limit = Math.min(k, q.length);
            for (int i = 0; i < limit; i++) {
                if (q[i]) {
                    hits++;
                    break;
                }
            }
        }
        return (double) hits / queries.length;
    }
}
