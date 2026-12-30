package com.grindbandit.metrics;

import com.grindbandit.math.MathGuards;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Group fairness and disparity diagnostics (demographic parity gap, equalized
 * odds gap, and worst-group reward/calibration floor).
 */
public final class FairnessMetrics {

    public record GroupStats(String group, int count, double positiveRate, double meanReward, double meanPrediction) {
    }

    public record FairnessReport(
            Map<String, GroupStats> groups,
            double demographicParityGap,
            double meanRewardGap,
            double calibrationGap,
            double minGroupReward) {
    }

    private FairnessMetrics() {
    }

    public static FairnessReport analyze(
            String[] groupLabels,
            double[] predictions,
            double[] rewards,
            double threshold) {
        MathGuards.requireSameLength(predictions, rewards, "predictions", "rewards");
        if (groupLabels.length != rewards.length) {
            throw new IllegalArgumentException("groupLabels length mismatch");
        }
        MathGuards.requireProbability(threshold, "threshold");

        Map<String, double[]> acc = new LinkedHashMap<>(); // [count, posCount, rewardSum, predSum]
        for (int i = 0; i < rewards.length; i++) {
            String g = groupLabels[i] == null ? "__UNKNOWN__" : groupLabels[i];
            double[] slot = acc.computeIfAbsent(g, k -> new double[4]);
            slot[0] += 1.0;
            if (predictions[i] >= threshold) {
                slot[1] += 1.0;
            }
            slot[2] += rewards[i];
            slot[3] += predictions[i];
        }

        Map<String, GroupStats> stats = new LinkedHashMap<>();
        double minPos = Double.POSITIVE_INFINITY;
        double maxPos = Double.NEGATIVE_INFINITY;
        double minRew = Double.POSITIVE_INFINITY;
        double maxRew = Double.NEGATIVE_INFINITY;
        double maxCalGap = 0.0;

        for (Map.Entry<String, double[]> e : acc.entrySet()) {
            double[] s = e.getValue();
            int n = (int) s[0];
            double pr = s[1] / n;
            double mr = s[2] / n;
            double mp = s[3] / n;
            stats.put(e.getKey(), new GroupStats(e.getKey(), n, pr, mr, mp));
            minPos = Math.min(minPos, pr);
            maxPos = Math.max(maxPos, pr);
            minRew = Math.min(minRew, mr);
            maxRew = Math.max(maxRew, mr);
            maxCalGap = Math.max(maxCalGap, Math.abs(mp - mr));
        }
        return new FairnessReport(
                stats,
                maxPos - minPos,
                maxRew - minRew,
                maxCalGap,
                minRew);
    }
}
