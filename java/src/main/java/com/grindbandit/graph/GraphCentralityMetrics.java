package com.grindbandit.graph;

import java.util.Arrays;

/**
 * Computes graph centrality metrics including iterative PageRank and
 * normalized out-degree / in-degree scores.
 */
public final class GraphCentralityMetrics {

    private GraphCentralityMetrics() {}

    public static double[] pageRank(double[][] adjacency, double damping, int maxIter, double tol) {
        int n = adjacency.length;
        double[] outDegree = new double[n];
        for (int i = 0; i < n; i++) {
            double s = 0.0;
            for (int j = 0; j < n; j++) {
                if (adjacency[i][j] > 0.0) s += adjacency[i][j];
            }
            outDegree[i] = s;
        }

        double[] rank = new double[n];
        Arrays.fill(rank, 1.0 / n);
        double[] next = new double[n];

        for (int iter = 0; iter < maxIter; iter++) {
            double danglingSum = 0.0;
            for (int i = 0; i < n; i++) {
                if (outDegree[i] == 0.0) danglingSum += rank[i];
            }
            double base = (1.0 - damping + damping * danglingSum) / n;
            Arrays.fill(next, base);

            for (int i = 0; i < n; i++) {
                if (outDegree[i] > 0.0) {
                    double share = damping * rank[i] / outDegree[i];
                    for (int j = 0; j < n; j++) {
                        if (adjacency[i][j] > 0.0) {
                            next[j] += share * adjacency[i][j];
                        }
                    }
                }
            }
            double diff = 0.0;
            for (int i = 0; i < n; i++) {
                diff += Math.abs(next[i] - rank[i]);
                rank[i] = next[i];
            }
            if (diff <= tol) {
                break;
            }
        }
        return rank;
    }
}
