package com.grindbandit.metrics;

import com.grindbandit.math.MathGuards;
import java.util.Arrays;

/**
 * Information-retrieval and recommendation ranking metrics: NDCG@K, MRR,
 * MAP@K, Precision@K, Recall@K, and HitRate@K.
 */
public final class RankingMetrics {

    private RankingMetrics() {
    }

    public static double dcgAtK(double[] relevances, int k) {
        MathGuards.requireNonEmpty(relevances, "relevances");
        MathGuards.requirePositiveInt(k, "k");
        int limit = Math.min(k, relevances.length);
        double dcg = 0.0;
        for (int i = 0; i < limit; i++) {
            double rel = MathGuards.requireNonNegative(relevances[i], "relevances[" + i + "]");
            dcg += (Math.pow(2.0, rel) - 1.0) / (Math.log(i + 2.0) / Math.log(2.0));
        }
        return dcg;
    }

    public static double ndcgAtK(double[] relevances, int k) {
        double actual = dcgAtK(relevances, k);
        double[] ideal = relevances.clone();
        Arrays.sort(ideal);
        for (int l = 0, r = ideal.length - 1; l < r; l++, r--) {
            double tmp = ideal[l];
            ideal[l] = ideal[r];
            ideal[r] = tmp;
        }
        double idcg = dcgAtK(ideal, k);
        return idcg <= 1e-18 ? 0.0 : actual / idcg;
    }

    public static double reciprocalRank(boolean[] relevant) {
        MathGuards.requireNonNull(relevant, "relevant");
        for (int i = 0; i < relevant.length; i++) {
            if (relevant[i]) {
                return 1.0 / (i + 1);
            }
        }
        return 0.0;
    }

    public static double precisionAtK(boolean[] relevant, int k) {
        MathGuards.requireNonNull(relevant, "relevant");
        MathGuards.requirePositiveInt(k, "k");
        int limit = Math.min(k, relevant.length);
        int hits = 0;
        for (int i = 0; i < limit; i++) {
            if (relevant[i]) {
                hits++;
            }
        }
        return (double) hits / k;
    }

    public static double recallAtK(boolean[] relevant, int k, int totalRelevant) {
        MathGuards.requireNonNull(relevant, "relevant");
        MathGuards.requirePositiveInt(k, "k");
        if (totalRelevant <= 0) {
            return 0.0;
        }
        int limit = Math.min(k, relevant.length);
        int hits = 0;
        for (int i = 0; i < limit; i++) {
            if (relevant[i]) {
                hits++;
            }
        }
        return Math.min(1.0, (double) hits / totalRelevant);
    }

    public static double hitRateAtK(boolean[] relevant, int k) {
        MathGuards.requireNonNull(relevant, "relevant");
        MathGuards.requirePositiveInt(k, "k");
        int limit = Math.min(k, relevant.length);
        for (int i = 0; i < limit; i++) {
            if (relevant[i]) {
                return 1.0;
            }
        }
        return 0.0;
    }

    public static double averagePrecisionAtK(boolean[] relevant, int k) {
        MathGuards.requireNonNull(relevant, "relevant");
        MathGuards.requirePositiveInt(k, "k");
        int limit = Math.min(k, relevant.length);
        int hits = 0;
        double sum = 0.0;
        for (int i = 0; i < limit; i++) {
            if (relevant[i]) {
                hits++;
                sum += (double) hits / (i + 1);
            }
        }
        return hits == 0 ? 0.0 : sum / hits;
    }
}
