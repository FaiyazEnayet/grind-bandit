package com.grindbandit.fairness;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Computes demographic parity difference and disparate impact ratio across
 * protected or cohort groups for binary bandit treatment assignments.
 */
public final class DemographicParityMetric {

    public static final class Report {
        public final Map<String, Double> positiveRates;
        public final double maxDifference;
        public final double disparateImpactRatio;
        public final double minRate;
        public final double maxRate;

        public Report(Map<String, Double> positiveRates, double maxDifference,
                      double disparateImpactRatio, double minRate, double maxRate) {
            this.positiveRates = positiveRates;
            this.maxDifference = maxDifference;
            this.disparateImpactRatio = disparateImpactRatio;
            this.minRate = minRate;
            this.maxRate = maxRate;
        }

        public boolean passesFourFifthsRule() {
            return disparateImpactRatio >= 0.8;
        }
    }

    private DemographicParityMetric() {}

    public static Report evaluate(String[] groups, int[] positiveOutcome) {
        if (groups.length != positiveOutcome.length || groups.length == 0) {
            throw new IllegalArgumentException("Groups and outcomes must match and be non-empty");
        }
        Map<String, Integer> totals = new LinkedHashMap<>();
        Map<String, Integer> positives = new LinkedHashMap<>();
        for (int i = 0; i < groups.length; i++) {
            String g = groups[i];
            totals.merge(g, 1, Integer::sum);
            positives.merge(g, positiveOutcome[i] > 0 ? 1 : 0, Integer::sum);
        }
        Map<String, Double> rates = new LinkedHashMap<>();
        double minR = 1.0;
        double maxR = 0.0;
        for (String g : totals.keySet()) {
            double r = (double) positives.get(g) / totals.get(g);
            rates.put(g, r);
            if (r < minR) minR = r;
            if (r > maxR) maxR = r;
        }
        double ratio = maxR <= 1e-15 ? 1.0 : minR / maxR;
        return new Report(rates, maxR - minR, ratio, minR, maxR);
    }
}
