package com.grindbandit.research;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import java.util.Arrays;
import java.util.Comparator;

/**
 * Alignment diagnostics between immediate proxy rewards and delayed transfer
 * outcomes matching {@code grindbandit.research.proxy_alignment}.
 *
 * <p>Computes Pearson correlation, Spearman rank correlation (with average-rank
 * tie handling), Kendall tau-a, NDCG@k, and regret gap caused by selecting
 * under the proxy rather than the target metric.
 */
public final class ProxyAlignment {

    public record AlignmentReport(
            int nItems,
            double pearson,
            double spearman,
            double kendallTau,
            double ndcgAtK,
            double topKOverlap,
            double proxySelectionGap,
            boolean aligned) {
    }

    private ProxyAlignment() {
    }

    /**
     * Average-rank array matching {@code scipy.stats.rankdata(method="average")}.
     */
    public static double[] averageRanks(double[] values) {
        MathGuards.requireNonEmpty(values, "values");
        int n = values.length;
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        Arrays.sort(order, Comparator.comparingDouble(i -> values[i]));
        double[] ranks = new double[n];
        int i = 0;
        while (i < n) {
            int j = i;
            while (j + 1 < n && Double.compare(values[order[j + 1]], values[order[i]]) == 0) {
                j++;
            }
            double avgRank = 0.5 * (i + j) + 1.0;
            for (int k = i; k <= j; k++) {
                ranks[order[k]] = avgRank;
            }
            i = j + 1;
        }
        return ranks;
    }

    public static double spearmanCorrelation(double[] x, double[] y) {
        MathGuards.requireSameLength(x, y, "x", "y");
        if (x.length < 2) {
            throw new IllegalArgumentException("At least 2 observations required for Spearman correlation");
        }
        return DescriptiveStats.pearsonCorrelation(averageRanks(x), averageRanks(y));
    }

    public static double kendallTau(double[] x, double[] y) {
        MathGuards.requireSameLength(x, y, "x", "y");
        int n = x.length;
        if (n < 2) {
            throw new IllegalArgumentException("At least 2 observations required for Kendall tau");
        }
        long concordant = 0;
        long discordant = 0;
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                double dx = x[i] - x[j];
                double dy = y[i] - y[j];
                double prod = dx * dy;
                if (prod > 0.0) {
                    concordant++;
                } else if (prod < 0.0) {
                    discordant++;
                }
            }
        }
        double denom = n * (double) (n - 1) / 2.0;
        return denom == 0.0 ? 0.0 : (concordant - discordant) / denom;
    }

    public static double ndcgAtK(double[] proxyScores, double[] trueRelevance, int k) {
        MathGuards.requireSameLength(proxyScores, trueRelevance, "proxyScores", "trueRelevance");
        MathGuards.requirePositiveInt(k, "k");
        int n = proxyScores.length;
        int kk = Math.min(k, n);

        // Shift relevance to non-negative scale if any negative values exist.
        double minRel = trueRelevance[0];
        for (double v : trueRelevance) {
            minRel = Math.min(minRel, v);
        }
        double shift = minRel < 0.0 ? -minRel : 0.0;

        Integer[] byProxy = new Integer[n];
        Integer[] byTrue = new Integer[n];
        for (int i = 0; i < n; i++) {
            byProxy[i] = i;
            byTrue[i] = i;
        }
        Arrays.sort(byProxy, Comparator.comparingDouble((Integer i) -> proxyScores[i]).reversed());
        Arrays.sort(byTrue, Comparator.comparingDouble((Integer i) -> trueRelevance[i]).reversed());

        double dcg = 0.0;
        double idcg = 0.0;
        for (int rank = 0; rank < kk; rank++) {
            double discount = 1.0 / (Math.log(rank + 2.0) / Math.log(2.0));
            dcg += (trueRelevance[byProxy[rank]] + shift) * discount;
            idcg += (trueRelevance[byTrue[rank]] + shift) * discount;
        }
        return idcg == 0.0 ? 1.0 : dcg / idcg;
    }

    public static double topKOverlap(double[] proxyScores, double[] trueScores, int k) {
        MathGuards.requireSameLength(proxyScores, trueScores, "proxyScores", "trueScores");
        int n = proxyScores.length;
        int kk = Math.min(MathGuards.requirePositiveInt(k, "k"), n);
        Integer[] byProxy = new Integer[n];
        Integer[] byTrue = new Integer[n];
        for (int i = 0; i < n; i++) {
            byProxy[i] = i;
            byTrue[i] = i;
        }
        Arrays.sort(byProxy, Comparator.comparingDouble((Integer i) -> proxyScores[i]).reversed());
        Arrays.sort(byTrue, Comparator.comparingDouble((Integer i) -> trueScores[i]).reversed());
        java.util.Set<Integer> trueSet = new java.util.HashSet<>();
        for (int i = 0; i < kk; i++) {
            trueSet.add(byTrue[i]);
        }
        int overlap = 0;
        for (int i = 0; i < kk; i++) {
            if (trueSet.contains(byProxy[i])) {
                overlap++;
            }
        }
        return (double) overlap / kk;
    }

    public static AlignmentReport evaluate(double[] proxyScores, double[] targetScores, int k) {
        MathGuards.requireSameLength(proxyScores, targetScores, "proxyScores", "targetScores");
        if (proxyScores.length < 2) {
            throw new IllegalArgumentException("At least 2 items required for proxy alignment");
        }
        double pearson = DescriptiveStats.pearsonCorrelation(proxyScores, targetScores);
        double spearman = spearmanCorrelation(proxyScores, targetScores);
        double tau = kendallTau(proxyScores, targetScores);
        double ndcg = ndcgAtK(proxyScores, targetScores, k);
        double overlap = topKOverlap(proxyScores, targetScores, k);

        int proxyBest = 0;
        int trueBest = 0;
        for (int i = 1; i < proxyScores.length; i++) {
            if (proxyScores[i] > proxyScores[proxyBest]) {
                proxyBest = i;
            }
            if (targetScores[i] > targetScores[trueBest]) {
                trueBest = i;
            }
        }
        double gap = targetScores[trueBest] - targetScores[proxyBest];
        boolean aligned = spearman >= 0.5 && ndcg >= 0.85;
        return new AlignmentReport(proxyScores.length, pearson, spearman, tau, ndcg, overlap, gap, aligned);
    }
}
