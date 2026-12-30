package com.grindbandit.metrics.ranking;

/**
 * Precision@k, Recall@k, F1@k, and Average Precision (AP) calculators for
 * ranked recommendation slates.
 */
public final class PrecisionRecallAtK {

    public static final class Metrics {
        public final double precision;
        public final double recall;
        public final double f1;
        public final double averagePrecision;

        public Metrics(double precision, double recall, double f1, double averagePrecision) {
            this.precision = precision;
            this.recall = recall;
            this.f1 = f1;
            this.averagePrecision = averagePrecision;
        }
    }

    private PrecisionRecallAtK() {}

    public static Metrics evaluate(boolean[] relevant, int totalRelevant, int k) {
        int limit = Math.min(k, relevant.length);
        int hits = 0;
        double apSum = 0.0;
        for (int i = 0; i < limit; i++) {
            if (relevant[i]) {
                hits++;
                apSum += (double) hits / (i + 1.0);
            }
        }
        double precision = limit == 0 ? 0.0 : (double) hits / limit;
        double recall = totalRelevant <= 0 ? 0.0 : (double) hits / totalRelevant;
        double f1 = (precision + recall) <= 1e-15 ? 0.0 : (2.0 * precision * recall) / (precision + recall);
        double ap = totalRelevant <= 0 ? 0.0 : apSum / Math.min(totalRelevant, Math.max(1, limit));
        return new Metrics(precision, recall, f1, ap);
    }
}
