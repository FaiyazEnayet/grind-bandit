package com.grindbandit.evaluation;

import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * In-memory experiment run registry storing hyperparameters, metrics, tags,
 * and ranking queries across policy sweeps.
 */
public final class ExperimentRegistry {

    public record RunRecord(
            String runId,
            String policyName,
            long seed,
            Map<String, String> params,
            Map<String, Double> metrics,
            String status) {
        public RunRecord {
            MathGuards.requireNonBlank(runId, "runId");
            MathGuards.requireNonBlank(policyName, "policyName");
            params = Collections.unmodifiableMap(new LinkedHashMap<>(params));
            metrics = Collections.unmodifiableMap(new LinkedHashMap<>(metrics));
            status = status == null ? "COMPLETED" : status;
        }
    }

    private final List<RunRecord> runs = new ArrayList<>();

    public void record(RunRecord run) {
        MathGuards.requireNonNull(run, "run");
        runs.add(run);
    }

    public List<RunRecord> all() {
        return Collections.unmodifiableList(new ArrayList<>(runs));
    }

    public List<RunRecord> byPolicy(String policyName) {
        List<RunRecord> out = new ArrayList<>();
        for (RunRecord r : runs) {
            if (r.policyName().equals(policyName)) {
                out.add(r);
            }
        }
        return out;
    }

    public List<RunRecord> topKByMetric(String metricName, int k, boolean higherIsBetter) {
        MathGuards.requireNonBlank(metricName, "metricName");
        MathGuards.requirePositiveInt(k, "k");
        List<RunRecord> filtered = new ArrayList<>();
        for (RunRecord r : runs) {
            Double v = r.metrics().get(metricName);
            if (v != null && Double.isFinite(v)) {
                filtered.add(r);
            }
        }
        Comparator<RunRecord> cmp = Comparator.comparingDouble(r -> r.metrics().get(metricName));
        if (higherIsBetter) {
            cmp = cmp.reversed();
        }
        filtered.sort(cmp);
        return filtered.subList(0, Math.min(k, filtered.size()));
    }

    public int size() {
        return runs.size();
    }
}
