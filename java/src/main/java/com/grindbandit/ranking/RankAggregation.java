package com.grindbandit.ranking;

import java.util.Arrays;
import java.util.List;

/**
 * Rank aggregation utilities combining multiple ranked lists via Borda count
 * and Reciprocal Rank Fusion (RRF).
 */
public final class RankAggregation {

    private RankAggregation() {}

    public static double[] bordaScores(List<int[]> rankings, int numItems) {
        double[] scores = new double[numItems];
        for (int[] rank : rankings) {
            int len = rank.length;
            for (int pos = 0; pos < len; pos++) {
                int item = rank[pos];
                if (item >= 0 && item < numItems) {
                    scores[item] += (len - pos);
                }
            }
        }
        return scores;
    }

    public static double[] reciprocalRankFusion(List<int[]> rankings, int numItems, double k) {
        double[] scores = new double[numItems];
        for (int[] rank : rankings) {
            for (int pos = 0; pos < rank.length; pos++) {
                int item = rank[pos];
                if (item >= 0 && item < numItems) {
                    scores[item] += 1.0 / (k + pos + 1.0);
                }
            }
        }
        return scores;
    }

    public static int[] orderByScoreDesc(double[] scores) {
        Integer[] order = new Integer[scores.length];
        for (int i = 0; i < scores.length; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> {
            int cmp = Double.compare(scores[b], scores[a]);
            return cmp != 0 ? cmp : Integer.compare(a, b);
        });
        int[] out = new int[scores.length];
        for (int i = 0; i < scores.length; i++) out[i] = order[i];
        return out;
    }
}
