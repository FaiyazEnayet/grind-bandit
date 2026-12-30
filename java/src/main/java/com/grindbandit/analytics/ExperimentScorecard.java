package com.grindbandit.analytics;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Multi-metric weighted scorecard for ranking candidate bandit policies across
 * reward, calibration, variance stability, and fairness metrics.
 */
public final class ExperimentScorecard {

    public static final class MetricDefinition {
        public final String key;
        public final double weight;
        public final boolean higherIsBetter;

        public MetricDefinition(String key, double weight, boolean higherIsBetter) {
            if (weight < 0.0) {
                throw new IllegalArgumentException("weight must be non-negative");
            }
            this.key = key;
            this.weight = weight;
            this.higherIsBetter = higherIsBetter;
        }
    }

    public static final class CandidateMetrics {
        public final String name;
        public final Map<String, Double> metrics;

        public CandidateMetrics(String name, Map<String, Double> metrics) {
            this.name = name;
            this.metrics = Collections.unmodifiableMap(new LinkedHashMap<>(metrics));
        }
    }

    public static final class ScoredCandidate {
        public final String name;
        public final double compositeScore;
        public final Map<String, Double> normalizedMetrics;
        public final int rank;

        public ScoredCandidate(
                String name, double compositeScore, Map<String, Double> normalizedMetrics, int rank) {
            this.name = name;
            this.compositeScore = compositeScore;
            this.normalizedMetrics = Collections.unmodifiableMap(normalizedMetrics);
            this.rank = rank;
        }
    }

    private ExperimentScorecard() {}

    public static List<ScoredCandidate> scoreAndRank(
            List<CandidateMetrics> candidates, List<MetricDefinition> definitions) {
        if (candidates == null || candidates.isEmpty()) {
            return Collections.emptyList();
        }
        if (definitions == null || definitions.isEmpty()) {
            throw new IllegalArgumentException("definitions must be non-empty");
        }

        double totalWeight = 0.0;
        for (MetricDefinition d : definitions) {
            totalWeight += d.weight;
        }
        if (totalWeight <= 0.0) {
            throw new IllegalArgumentException("Total metric weight must be positive");
        }

        Map<String, Double> minMap = new LinkedHashMap<>();
        Map<String, Double> maxMap = new LinkedHashMap<>();
        for (MetricDefinition d : definitions) {
            double min = Double.POSITIVE_INFINITY;
            double max = Double.NEGATIVE_INFINITY;
            for (CandidateMetrics c : candidates) {
                Double v = c.metrics.get(d.key);
                if (v != null && Double.isFinite(v)) {
                    if (v < min) min = v;
                    if (v > max) max = v;
                }
            }
            minMap.put(d.key, min);
            maxMap.put(d.key, max);
        }

        List<ScoredCandidate> preliminary = new ArrayList<>();
        for (CandidateMetrics c : candidates) {
            Map<String, Double> norm = new LinkedHashMap<>();
            double score = 0.0;
            for (MetricDefinition d : definitions) {
                double min = minMap.get(d.key);
                double max = maxMap.get(d.key);
                Double raw = c.metrics.get(d.key);
                double nVal;
                if (raw == null || !Double.isFinite(raw) || !Double.isFinite(min)) {
                    nVal = 0.0;
                } else if (max == min) {
                    nVal = 1.0;
                } else {
                    nVal = (raw - min) / (max - min);
                    if (!d.higherIsBetter) {
                        nVal = 1.0 - nVal;
                    }
                }
                norm.put(d.key, nVal);
                score += (d.weight / totalWeight) * nVal;
            }
            preliminary.add(new ScoredCandidate(c.name, score, norm, 0));
        }

        preliminary.sort(Comparator.comparingDouble((ScoredCandidate s) -> s.compositeScore)
                .reversed()
                .thenComparing(s -> s.name));

        List<ScoredCandidate> ranked = new ArrayList<>(preliminary.size());
        for (int i = 0; i < preliminary.size(); i++) {
            ScoredCandidate s = preliminary.get(i);
            ranked.add(new ScoredCandidate(s.name, s.compositeScore, s.normalizedMetrics, i + 1));
        }
        return ranked;
    }

    public static String toMarkdown(List<ScoredCandidate> ranked, List<MetricDefinition> definitions) {
        StringBuilder sb = new StringBuilder();
        sb.append("| Rank | Policy | Composite |");
        for (MetricDefinition d : definitions) {
            sb.append(" ").append(d.key).append(" |");
        }
        sb.append('\n');
        sb.append("| ---: | --- | ---: |");
        for (int i = 0; i < definitions.size(); i++) {
            sb.append(" ---: |");
        }
        sb.append('\n');
        for (ScoredCandidate s : ranked) {
            sb.append(String.format("| %d | %s | %.4f |", s.rank, s.name, s.compositeScore));
            for (MetricDefinition d : definitions) {
                sb.append(String.format(" %.3f |", s.normalizedMetrics.getOrDefault(d.key, 0.0)));
            }
            sb.append('\n');
        }
        return sb.toString();
    }
}
