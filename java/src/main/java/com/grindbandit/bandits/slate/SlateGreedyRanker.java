package com.grindbandit.bandits.slate;

import java.util.Arrays;

/**
 * Deterministic diversity-aware greedy slate ranker implementing
 * Maximal Marginal Relevance (MMR) over item relevance and similarity matrix.
 */
public final class SlateGreedyRanker {

    private SlateGreedyRanker() {}

    public static int[] rankTopK(double[] scores, int k) {
        int n = scores.length;
        int limit = Math.max(0, Math.min(k, n));
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> {
            int cmp = Double.compare(scores[b], scores[a]);
            return cmp != 0 ? cmp : Integer.compare(a, b);
        });
        int[] out = new int[limit];
        for (int i = 0; i < limit; i++) {
            out[i] = order[i];
        }
        return out;
    }

    public static int[] rankMmr(double[] relevance, double[][] similarity, int k, double lambda) {
        int n = relevance.length;
        int limit = Math.max(0, Math.min(k, n));
        boolean[] selected = new boolean[n];
        int[] slate = new int[limit];

        for (int step = 0; step < limit; step++) {
            int bestIdx = -1;
            double bestMmr = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < n; i++) {
                if (selected[i]) continue;
                double maxSim = 0.0;
                if (step > 0) {
                    for (int s = 0; s < step; s++) {
                        double sim = similarity[i][slate[s]];
                        if (sim > maxSim) maxSim = sim;
                    }
                }
                double mmr = lambda * relevance[i] - (1.0 - lambda) * maxSim;
                if (mmr > bestMmr) {
                    bestMmr = mmr;
                    bestIdx = i;
                }
            }
            selected[bestIdx] = true;
            slate[step] = bestIdx;
        }
        return slate;
    }

    public static double slateDiversity(int[] slate, double[][] similarity) {
        if (slate.length <= 1) {
            return 1.0;
        }
        double sumDist = 0.0;
        int pairs = 0;
        for (int i = 0; i < slate.length; i++) {
            for (int j = i + 1; j < slate.length; j++) {
                sumDist += (1.0 - similarity[slate[i]][slate[j]]);
                pairs++;
            }
        }
        return sumDist / pairs;
    }
}
