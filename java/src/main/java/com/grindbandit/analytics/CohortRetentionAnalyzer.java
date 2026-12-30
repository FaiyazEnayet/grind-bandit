package com.grindbandit.analytics;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Computes period-over-period cohort retention matrices and summary curves
 * for learner engagement and bandit policy evaluation cohorts.
 */
public final class CohortRetentionAnalyzer {

    public static final class RetentionEvent {
        public final String userId;
        public final String cohortKey;
        public final int periodIndex;
        public final double value;

        public RetentionEvent(String userId, String cohortKey, int periodIndex, double value) {
            if (userId == null || userId.isEmpty()) {
                throw new IllegalArgumentException("userId must be non-empty");
            }
            if (cohortKey == null || cohortKey.isEmpty()) {
                throw new IllegalArgumentException("cohortKey must be non-empty");
            }
            if (periodIndex < 0) {
                throw new IllegalArgumentException("periodIndex must be non-negative");
            }
            this.userId = userId;
            this.cohortKey = cohortKey;
            this.periodIndex = periodIndex;
            this.value = value;
        }
    }

    public static final class CohortRow {
        public final String cohortKey;
        public final int cohortSize;
        public final int[] activeCounts;
        public final double[] retentionRates;
        public final double[] meanValuePerActive;

        public CohortRow(
                String cohortKey,
                int cohortSize,
                int[] activeCounts,
                double[] retentionRates,
                double[] meanValuePerActive) {
            this.cohortKey = cohortKey;
            this.cohortSize = cohortSize;
            this.activeCounts = activeCounts;
            this.retentionRates = retentionRates;
            this.meanValuePerActive = meanValuePerActive;
        }
    }

    public static final class RetentionReport {
        public final List<CohortRow> rows;
        public final int maxPeriod;
        public final double[] weightedRetentionCurve;
        public final double[] unweightedRetentionCurve;

        public RetentionReport(
                List<CohortRow> rows,
                int maxPeriod,
                double[] weightedRetentionCurve,
                double[] unweightedRetentionCurve) {
            this.rows = Collections.unmodifiableList(rows);
            this.maxPeriod = maxPeriod;
            this.weightedRetentionCurve = weightedRetentionCurve;
            this.unweightedRetentionCurve = unweightedRetentionCurve;
        }

        public double retentionAt(int period) {
            if (period < 0 || period > maxPeriod) {
                throw new IllegalArgumentException("period out of range: " + period);
            }
            return weightedRetentionCurve[period];
        }

        public double areaUnderCurve() {
            if (weightedRetentionCurve.length <= 1) {
                return weightedRetentionCurve.length == 1 ? weightedRetentionCurve[0] : 0.0;
            }
            double sum = 0.0;
            for (int i = 0; i < weightedRetentionCurve.length - 1; i++) {
                sum += 0.5 * (weightedRetentionCurve[i] + weightedRetentionCurve[i + 1]);
            }
            return sum;
        }

        public String toMarkdown() {
            StringBuilder sb = new StringBuilder();
            sb.append("| Cohort | Size |");
            for (int p = 0; p <= maxPeriod; p++) {
                sb.append(" P").append(p).append(" |");
            }
            sb.append('\n');
            sb.append("| --- | ---: |");
            for (int p = 0; p <= maxPeriod; p++) {
                sb.append(" ---: |");
            }
            sb.append('\n');
            for (CohortRow row : rows) {
                sb.append("| ").append(row.cohortKey).append(" | ").append(row.cohortSize).append(" |");
                for (int p = 0; p <= maxPeriod; p++) {
                    sb.append(String.format(" %.1f%% |", row.retentionRates[p] * 100.0));
                }
                sb.append('\n');
            }
            sb.append("| Weighted Avg | - |");
            for (int p = 0; p <= maxPeriod; p++) {
                sb.append(String.format(" %.1f%% |", weightedRetentionCurve[p] * 100.0));
            }
            sb.append('\n');
            return sb.toString();
        }
    }

    private CohortRetentionAnalyzer() {}

    public static RetentionReport analyze(List<RetentionEvent> events) {
        if (events == null || events.isEmpty()) {
            return new RetentionReport(Collections.emptyList(), 0, new double[0], new double[0]);
        }

        Map<String, Map<String, Map<Integer, Double>>> byCohortUserPeriod = new TreeMap<>();
        int maxPeriod = 0;

        for (RetentionEvent e : events) {
            if (e.periodIndex > maxPeriod) {
                maxPeriod = e.periodIndex;
            }
            byCohortUserPeriod
                    .computeIfAbsent(e.cohortKey, k -> new LinkedHashMap<>())
                    .computeIfAbsent(e.userId, k -> new LinkedHashMap<>())
                    .merge(e.periodIndex, e.value, Double::sum);
        }

        List<CohortRow> rows = new ArrayList<>();
        double[] weightedNum = new double[maxPeriod + 1];
        double[] weightedDen = new double[maxPeriod + 1];
        double[] unweightedSum = new double[maxPeriod + 1];

        for (Map.Entry<String, Map<String, Map<Integer, Double>>> entry : byCohortUserPeriod.entrySet()) {
            String cohort = entry.getKey();
            Map<String, Map<Integer, Double>> users = entry.getValue();
            int size = users.size();
            int[] active = new int[maxPeriod + 1];
            double[] valueSum = new double[maxPeriod + 1];

            for (Map<Integer, Double> periods : users.values()) {
                for (Map.Entry<Integer, Double> pe : periods.entrySet()) {
                    int p = pe.getKey();
                    active[p]++;
                    valueSum[p] += pe.getValue();
                }
            }

            double[] rates = new double[maxPeriod + 1];
            double[] means = new double[maxPeriod + 1];
            for (int p = 0; p <= maxPeriod; p++) {
                rates[p] = size > 0 ? (double) active[p] / size : 0.0;
                means[p] = active[p] > 0 ? valueSum[p] / active[p] : 0.0;
                weightedNum[p] += active[p];
                weightedDen[p] += size;
                unweightedSum[p] += rates[p];
            }
            rows.add(new CohortRow(cohort, size, active, rates, means));
        }

        double[] weightedCurve = new double[maxPeriod + 1];
        double[] unweightedCurve = new double[maxPeriod + 1];
        for (int p = 0; p <= maxPeriod; p++) {
            weightedCurve[p] = weightedDen[p] > 0.0 ? weightedNum[p] / weightedDen[p] : 0.0;
            unweightedCurve[p] = rows.isEmpty() ? 0.0 : unweightedSum[p] / rows.size();
        }
        return new RetentionReport(rows, maxPeriod, weightedCurve, unweightedCurve);
    }

    public static double estimateChurnHazard(RetentionReport report, int fromPeriod, int toPeriod) {
        if (fromPeriod < 0 || toPeriod <= fromPeriod || toPeriod > report.maxPeriod) {
            throw new IllegalArgumentException("Invalid period range: " + fromPeriod + " to " + toPeriod);
        }
        double start = report.weightedRetentionCurve[fromPeriod];
        double end = report.weightedRetentionCurve[toPeriod];
        if (start <= 0.0) {
            return 0.0;
        }
        double ratio = Math.max(0.0, Math.min(1.0, end / start));
        return 1.0 - ratio;
    }

    public static double estimateExpectedLifetime(RetentionReport report) {
        double sum = 0.0;
        for (double r : report.weightedRetentionCurve) {
            sum += r;
        }
        return sum;
    }

    public static RetentionReport compareDiff(RetentionReport treatment, RetentionReport control) {
        int maxP = Math.min(treatment.maxPeriod, control.maxPeriod);
        double[] diffWeighted = new double[maxP + 1];
        double[] diffUnweighted = new double[maxP + 1];
        for (int p = 0; p <= maxP; p++) {
            diffWeighted[p] = treatment.weightedRetentionCurve[p] - control.weightedRetentionCurve[p];
            diffUnweighted[p] = treatment.unweightedRetentionCurve[p] - control.unweightedRetentionCurve[p];
        }
        return new RetentionReport(Collections.emptyList(), maxP, diffWeighted, diffUnweighted);
    }
}
