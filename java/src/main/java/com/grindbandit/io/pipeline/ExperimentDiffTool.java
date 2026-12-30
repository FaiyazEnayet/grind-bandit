package com.grindbandit.io.pipeline;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

/**
 * Compares two experiment metric snapshots and highlights regressions,
 * improvements, and missing keys within configurable tolerances.
 */
public final class ExperimentDiffTool {

    public enum ChangeKind {
        UNCHANGED,
        IMPROVED,
        REGRESSED,
        ADDED,
        REMOVED
    }

    public static final class MetricDiff {
        public final String metricName;
        public final Double baseline;
        public final Double candidate;
        public final Double delta;
        public final Double relativeDelta;
        public final ChangeKind kind;

        public MetricDiff(
                String metricName,
                Double baseline,
                Double candidate,
                Double delta,
                Double relativeDelta,
                ChangeKind kind) {
            this.metricName = metricName;
            this.baseline = baseline;
            this.candidate = candidate;
            this.delta = delta;
            this.relativeDelta = relativeDelta;
            this.kind = kind;
        }
    }

    public static final class DiffReport {
        public final List<MetricDiff> diffs;
        public final int regressionCount;
        public final int improvementCount;

        public DiffReport(List<MetricDiff> diffs) {
            this.diffs = Collections.unmodifiableList(diffs);
            int reg = 0;
            int imp = 0;
            for (MetricDiff d : diffs) {
                if (d.kind == ChangeKind.REGRESSED) reg++;
                if (d.kind == ChangeKind.IMPROVED) imp++;
            }
            this.regressionCount = reg;
            this.improvementCount = imp;
        }

        public boolean hasRegressions() {
            return regressionCount > 0;
        }

        public String toMarkdown() {
            StringBuilder sb = new StringBuilder();
            sb.append("| Metric | Baseline | Candidate | Delta | Rel % | Status |\n");
            sb.append("| --- | ---: | ---: | ---: | ---: | --- |\n");
            for (MetricDiff d : diffs) {
                String b = d.baseline == null ? "-" : String.format("%.6f", d.baseline);
                String c = d.candidate == null ? "-" : String.format("%.6f", d.candidate);
                String del = d.delta == null ? "-" : String.format("%+.6f", d.delta);
                String rel = d.relativeDelta == null ? "-" : String.format("%+.2f%%", d.relativeDelta * 100.0);
                sb.append(String.format("| %s | %s | %s | %s | %s | %s |\n",
                        d.metricName, b, c, del, rel, d.kind));
            }
            return sb.toString();
        }
    }

    private ExperimentDiffTool() {}

    public static DiffReport compare(
            Map<String, Double> baseline,
            Map<String, Double> candidate,
            Set<String> lowerIsBetterMetrics,
            double absTolerance) {
        Set<String> keys = new TreeSet<>();
        keys.addAll(baseline.keySet());
        keys.addAll(candidate.keySet());

        List<MetricDiff> diffs = new ArrayList<>();
        for (String key : keys) {
            Double b = baseline.get(key);
            Double c = candidate.get(key);
            if (b == null && c != null) {
                diffs.add(new MetricDiff(key, null, c, null, null, ChangeKind.ADDED));
                continue;
            }
            if (b != null && c == null) {
                diffs.add(new MetricDiff(key, b, null, null, null, ChangeKind.REMOVED));
                continue;
            }
            double delta = c - b;
            Double rel = Math.abs(b) > 1e-12 ? delta / Math.abs(b) : null;
            if (Math.abs(delta) <= absTolerance) {
                diffs.add(new MetricDiff(key, b, c, delta, rel, ChangeKind.UNCHANGED));
            } else {
                boolean lowerIsBetter = lowerIsBetterMetrics != null && lowerIsBetterMetrics.contains(key);
                boolean improved = lowerIsBetter ? delta < 0.0 : delta > 0.0;
                diffs.add(new MetricDiff(key, b, c, delta, rel,
                        improved ? ChangeKind.IMPROVED : ChangeKind.REGRESSED));
            }
        }
        return new DiffReport(diffs);
    }
}
