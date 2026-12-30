package com.grindbandit.ml;

/**
 * Unsupervised clustering quality metrics: Silhouette score, Davies-Bouldin
 * index, and within-cluster sum of squares (inertia).
 */
public final class ClusterEvaluator {

    private ClusterEvaluator() {}

    public static double silhouetteScore(double[][] X, int[] labels) {
        int n = X.length;
        if (n < 2) return 0.0;
        double sum = 0.0;

        for (int i = 0; i < n; i++) {
            int ci = labels[i];
            double intraSum = 0.0;
            int intraCount = 0;

            java.util.Map<Integer, double[]> inter = new java.util.HashMap<>();
            for (int j = 0; j < n; j++) {
                if (i == j) continue;
                double dist = euclidean(X[i], X[j]);
                if (labels[j] == ci) {
                    intraSum += dist;
                    intraCount++;
                } else {
                    double[] agg = inter.computeIfAbsent(labels[j], k -> new double[2]);
                    agg[0] += dist;
                    agg[1] += 1.0;
                }
            }
            if (intraCount == 0 || inter.isEmpty()) {
                continue;
            }
            double a = intraSum / intraCount;
            double b = Double.POSITIVE_INFINITY;
            for (double[] agg : inter.values()) {
                double meanD = agg[0] / agg[1];
                if (meanD < b) b = meanD;
            }
            double denom = Math.max(a, b);
            sum += denom > 1e-12 ? (b - a) / denom : 0.0;
        }
        return sum / n;
    }

    public static double inertia(double[][] X, int[] labels, double[][] centroids) {
        double sse = 0.0;
        for (int i = 0; i < X.length; i++) {
            double[] c = centroids[labels[i]];
            for (int d = 0; d < X[i].length; d++) {
                double diff = X[i][d] - c[d];
                sse += diff * diff;
            }
        }
        return sse;
    }

    private static double euclidean(double[] a, double[] b) {
        double s = 0.0;
        for (int i = 0; i < a.length; i++) {
            double d = a[i] - b[i];
            s += d * d;
        }
        return Math.sqrt(s);
    }
}
