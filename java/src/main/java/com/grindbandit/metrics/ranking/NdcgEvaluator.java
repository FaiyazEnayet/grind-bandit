package com.grindbandit.metrics.ranking;

import java.util.Arrays;

/**
 * Discounted Cumulative Gain (DCG) and Normalized DCG (NDCG@k) evaluators
 * supporting both exponential gain (2^rel - 1) and linear gain conventions.
 */
public final class NdcgEvaluator {

    private NdcgEvaluator() {}

    public static double dcg(double[] relevances, int k, boolean exponentialGain) {
        int limit = Math.min(k, relevances.length);
        double score = 0.0;
        for (int i = 0; i < limit; i++) {
            double rel = Math.max(0.0, relevances[i]);
            double gain = exponentialGain ? Math.expm1(rel * Math.log(2.0)) : rel;
            double discount = Math.log(i + 2.0) / Math.log(2.0);
            score += gain / discount;
        }
        return score;
    }

    public static double ndcg(double[] relevances, int k, boolean exponentialGain) {
        double actual = dcg(relevances, k, exponentialGain);
        double[] ideal = Arrays.copyOf(relevances, relevances.length);
        Arrays.sort(ideal);
        for (int i = 0, j = ideal.length - 1; i < j; i++, j--) {
            double tmp = ideal[i];
            ideal[i] = ideal[j];
            ideal[j] = tmp;
        }
        double idcg = dcg(ideal, k, exponentialGain);
        return idcg <= 1e-15 ? 0.0 : actual / idcg;
    }

    public static double meanNdcg(double[][] batchRelevances, int k, boolean exponentialGain) {
        if (batchRelevances == null || batchRelevances.length == 0) return 0.0;
        double sum = 0.0;
        for (double[] row : batchRelevances) {
            sum += ndcg(row, k, exponentialGain);
        }
        return sum / batchRelevances.length;
    }
}
