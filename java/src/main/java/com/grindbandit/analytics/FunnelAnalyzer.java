package com.grindbandit.analytics;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Sequential conversion funnel analyzer supporting ordered step tracking,
 * drop-off attribution, and segment-level conversion comparisons.
 */
public final class FunnelAnalyzer {

    public static final class StepEvent {
        public final String actorId;
        public final String stepName;
        public final long timestampMs;
        public final String segment;

        public StepEvent(String actorId, String stepName, long timestampMs, String segment) {
            this.actorId = actorId;
            this.stepName = stepName;
            this.timestampMs = timestampMs;
            this.segment = segment == null ? "default" : segment;
        }
    }

    public static final class FunnelStepSummary {
        public final String stepName;
        public final int count;
        public final double stepConversionRate;
        public final double overallConversionRate;
        public final double dropOffRate;
        public final double medianTransitionSeconds;

        public FunnelStepSummary(
                String stepName,
                int count,
                double stepConversionRate,
                double overallConversionRate,
                double dropOffRate,
                double medianTransitionSeconds) {
            this.stepName = stepName;
            this.count = count;
            this.stepConversionRate = stepConversionRate;
            this.overallConversionRate = overallConversionRate;
            this.dropOffRate = dropOffRate;
            this.medianTransitionSeconds = medianTransitionSeconds;
        }
    }

    public static final class FunnelReport {
        public final List<FunnelStepSummary> steps;
        public final int enteredCount;
        public final int completedCount;
        public final double endToEndRate;

        public FunnelReport(List<FunnelStepSummary> steps) {
            this.steps = Collections.unmodifiableList(steps);
            this.enteredCount = steps.isEmpty() ? 0 : steps.get(0).count;
            this.completedCount = steps.isEmpty() ? 0 : steps.get(steps.size() - 1).count;
            this.endToEndRate = enteredCount > 0 ? (double) completedCount / enteredCount : 0.0;
        }

        public String biggestDropOffStep() {
            String worst = "";
            double maxDrop = -1.0;
            for (int i = 1; i < steps.size(); i++) {
                FunnelStepSummary s = steps.get(i);
                if (s.dropOffRate > maxDrop) {
                    maxDrop = s.dropOffRate;
                    worst = s.stepName;
                }
            }
            return worst;
        }

        public String toSummaryTable() {
            StringBuilder sb = new StringBuilder();
            sb.append("| Step | Actors | Step Conv | Overall Conv | Drop-off | Median Time (s) |\n");
            sb.append("| --- | ---: | ---: | ---: | ---: | ---: |\n");
            for (FunnelStepSummary s : steps) {
                sb.append(String.format(
                        "| %s | %d | %.2f%% | %.2f%% | %.2f%% | %.2f |\n",
                        s.stepName,
                        s.count,
                        s.stepConversionRate * 100.0,
                        s.overallConversionRate * 100.0,
                        s.dropOffRate * 100.0,
                        s.medianTransitionSeconds));
            }
            return sb.toString();
        }
    }

    private FunnelAnalyzer() {}

    public static FunnelReport compute(List<StepEvent> events, List<String> orderedSteps, long maxWindowMs) {
        if (orderedSteps == null || orderedSteps.isEmpty()) {
            throw new IllegalArgumentException("orderedSteps must be non-empty");
        }
        Map<String, List<StepEvent>> byActor = new LinkedHashMap<>();
        for (StepEvent e : events) {
            byActor.computeIfAbsent(e.actorId, k -> new ArrayList<>()).add(e);
        }

        int nSteps = orderedSteps.size();
        int[] counts = new int[nSteps];
        List<List<Double>> transitionSeconds = new ArrayList<>();
        for (int i = 0; i < nSteps; i++) {
            transitionSeconds.add(new ArrayList<>());
        }

        for (List<StepEvent> actorEvents : byActor.values()) {
            actorEvents.sort((a, b) -> Long.compare(a.timestampMs, b.timestampMs));
            long firstTs = -1L;
            long prevTs = -1L;
            int stepIdx = 0;

            for (StepEvent e : actorEvents) {
                if (stepIdx >= nSteps) {
                    break;
                }
                if (!e.stepName.equals(orderedSteps.get(stepIdx))) {
                    continue;
                }
                if (stepIdx == 0) {
                    firstTs = e.timestampMs;
                    prevTs = e.timestampMs;
                    counts[0]++;
                    transitionSeconds.get(0).add(0.0);
                    stepIdx++;
                } else {
                    if (maxWindowMs <= 0 || (e.timestampMs - firstTs) <= maxWindowMs) {
                        double dt = Math.max(0.0, (e.timestampMs - prevTs) / 1000.0);
                        transitionSeconds.get(stepIdx).add(dt);
                        counts[stepIdx]++;
                        prevTs = e.timestampMs;
                        stepIdx++;
                    }
                }
            }
        }

        List<FunnelStepSummary> summaries = new ArrayList<>();
        for (int i = 0; i < nSteps; i++) {
            double stepConv = i == 0 ? (counts[0] > 0 ? 1.0 : 0.0)
                    : (counts[i - 1] > 0 ? (double) counts[i] / counts[i - 1] : 0.0);
            double overallConv = counts[0] > 0 ? (double) counts[i] / counts[0] : 0.0;
            double dropOff = i == 0 ? 0.0 : 1.0 - stepConv;
            double medianSec = median(transitionSeconds.get(i));
            summaries.add(new FunnelStepSummary(
                    orderedSteps.get(i), counts[i], stepConv, overallConv, dropOff, medianSec));
        }
        return new FunnelReport(summaries);
    }

    public static Map<String, FunnelReport> computeBySegment(
            List<StepEvent> events, List<String> orderedSteps, long maxWindowMs) {
        Map<String, List<StepEvent>> segmented = new HashMap<>();
        for (StepEvent e : events) {
            segmented.computeIfAbsent(e.segment, k -> new ArrayList<>()).add(e);
        }
        Map<String, FunnelReport> out = new LinkedHashMap<>();
        List<String> keys = new ArrayList<>(segmented.keySet());
        Collections.sort(keys);
        for (String seg : keys) {
            out.put(seg, compute(segmented.get(seg), orderedSteps, maxWindowMs));
        }
        return out;
    }

    private static double median(List<Double> values) {
        if (values.isEmpty()) {
            return 0.0;
        }
        List<Double> copy = new ArrayList<>(values);
        Collections.sort(copy);
        int mid = copy.size() / 2;
        if (copy.size() % 2 == 1) {
            return copy.get(mid);
        }
        return 0.5 * (copy.get(mid - 1) + copy.get(mid));
    }
}
