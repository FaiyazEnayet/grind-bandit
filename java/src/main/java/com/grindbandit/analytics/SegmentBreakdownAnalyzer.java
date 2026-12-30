package com.grindbandit.analytics;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Slices experiment observations by categorical segment to detect Simpson's paradox,
 * heterogeneous reward lift, and worst-performing user slices.
 */
public final class SegmentBreakdownAnalyzer {

    public static final class Observation {
        public final String segment;
        public final double treatmentReward;
        public final double controlReward;
        public final double propensity;

        public Observation(String segment, double treatmentReward, double controlReward, double propensity) {
            this.segment = segment == null ? "unknown" : segment;
            this.treatmentReward = treatmentReward;
            this.controlReward = controlReward;
            this.propensity = propensity;
        }
    }

    public static final class SegmentStats {
        public final String segment;
        public final int count;
        public final double share;
        public final double meanTreatment;
        public final double meanControl;
        public final double meanLift;
        public final double liftStdError;
        public final double meanPropensity;

        public SegmentStats(
                String segment,
                int count,
                double share,
                double meanTreatment,
                double meanControl,
                double meanLift,
                double liftStdError,
                double meanPropensity) {
            this.segment = segment;
            this.count = count;
            this.share = share;
            this.meanTreatment = meanTreatment;
            this.meanControl = meanControl;
            this.meanLift = meanLift;
            this.liftStdError = liftStdError;
            this.meanPropensity = meanPropensity;
        }
    }

    private SegmentBreakdownAnalyzer() {}

    public static List<SegmentStats> analyze(List<Observation> observations) {
        if (observations == null || observations.isEmpty()) {
            return Collections.emptyList();
        }
        Map<String, List<Observation>> groups = new LinkedHashMap<>();
        for (Observation o : observations) {
            groups.computeIfAbsent(o.segment, k -> new ArrayList<>()).add(o);
        }

        int total = observations.size();
        List<SegmentStats> results = new ArrayList<>();

        for (Map.Entry<String, List<Observation>> e : groups.entrySet()) {
            List<Observation> rows = e.getValue();
            int n = rows.size();
            double sumT = 0.0;
            double sumC = 0.0;
            double sumP = 0.0;
            double sumLift = 0.0;

            for (Observation o : rows) {
                sumT += o.treatmentReward;
                sumC += o.controlReward;
                sumP += o.propensity;
                sumLift += (o.treatmentReward - o.controlReward);
            }
            double meanLift = sumLift / n;
            double var = 0.0;
            if (n > 1) {
                for (Observation o : rows) {
                    double d = (o.treatmentReward - o.controlReward) - meanLift;
                    var += d * d;
                }
                var /= (n - 1);
            }
            double se = n > 0 ? Math.sqrt(var / n) : 0.0;

            results.add(new SegmentStats(
                    e.getKey(),
                    n,
                    (double) n / total,
                    sumT / n,
                    sumC / n,
                    meanLift,
                    se,
                    sumP / n));
        }

        results.sort(Comparator.comparingDouble((SegmentStats s) -> s.meanLift).reversed());
        return results;
    }

    public static boolean hasSignFlip(List<SegmentStats> stats, double overallLift) {
        for (SegmentStats s : stats) {
            if (s.count >= 5 && overallLift != 0.0 && Math.signum(s.meanLift) != Math.signum(overallLift)) {
                return true;
            }
        }
        return false;
    }

    public static double heterogeneityIndex(List<SegmentStats> stats) {
        if (stats.size() <= 1) {
            return 0.0;
        }
        double weightedMean = 0.0;
        for (SegmentStats s : stats) {
            weightedMean += s.share * s.meanLift;
        }
        double weightedVar = 0.0;
        for (SegmentStats s : stats) {
            double d = s.meanLift - weightedMean;
            weightedVar += s.share * d * d;
        }
        return Math.sqrt(weightedVar);
    }
}
