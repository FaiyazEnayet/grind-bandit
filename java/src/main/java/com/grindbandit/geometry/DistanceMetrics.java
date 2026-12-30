package com.grindbandit.geometry;

/**
 * Standard vector and set distance metrics for nearest-neighbor matching,
 * clustering, and contextual similarity search.
 */
public final class DistanceMetrics {

    private DistanceMetrics() {}

    public static double euclidean(double[] a, double[] b) {
        double s = 0.0;
        for (int i = 0; i < a.length; i++) {
            double d = a[i] - b[i];
            s += d * d;
        }
        return Math.sqrt(s);
    }

    public static double manhattan(double[] a, double[] b) {
        double s = 0.0;
        for (int i = 0; i < a.length; i++) {
            s += Math.abs(a[i] - b[i]);
        }
        return s;
    }

    public static double chebyshev(double[] a, double[] b) {
        double m = 0.0;
        for (int i = 0; i < a.length; i++) {
            double d = Math.abs(a[i] - b[i]);
            if (d > m) m = d;
        }
        return m;
    }

    public static double minkowski(double[] a, double[] b, double p) {
        double s = 0.0;
        for (int i = 0; i < a.length; i++) {
            s += Math.pow(Math.abs(a[i] - b[i]), p);
        }
        return Math.pow(s, 1.0 / p);
    }

    public static double cosineSimilarity(double[] a, double[] b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < a.length; i++) {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        double denom = Math.sqrt(na) * Math.sqrt(nb);
        return denom > 1e-15 ? dot / denom : 0.0;
    }

    public static double cosineDistance(double[] a, double[] b) {
        return 1.0 - cosineSimilarity(a, b);
    }

    public static double jaccardDistance(boolean[] a, boolean[] b) {
        int inter = 0, union = 0;
        for (int i = 0; i < a.length; i++) {
            if (a[i] && b[i]) inter++;
            if (a[i] || b[i]) union++;
        }
        return union > 0 ? 1.0 - (double) inter / union : 0.0;
    }
}
