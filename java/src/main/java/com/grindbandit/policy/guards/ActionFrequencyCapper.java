package com.grindbandit.policy.guards;

import java.util.HashMap;
import java.util.Map;

/**
 * Per-action frequency capper preventing repeated exposure to the same
 * recommendation or drill item within a sliding step window.
 */
public final class ActionFrequencyCapper {

    private final int maxImpressions;
    private final Map<Integer, Integer> counts = new HashMap<>();

    public ActionFrequencyCapper(int maxImpressions) {
        if (maxImpressions <= 0) {
            throw new IllegalArgumentException("maxImpressions must be positive");
        }
        this.maxImpressions = maxImpressions;
    }

    public boolean isAllowed(int actionId) {
        return counts.getOrDefault(actionId, 0) < maxImpressions;
    }

    public void record(int actionId) {
        counts.merge(actionId, 1, Integer::sum);
    }

    public int count(int actionId) {
        return counts.getOrDefault(actionId, 0);
    }

    public double[] maskProbabilities(double[] probs) {
        double[] out = new double[probs.length];
        double sum = 0.0;
        for (int i = 0; i < probs.length; i++) {
            if (isAllowed(i)) {
                out[i] = Math.max(0.0, probs[i]);
                sum += out[i];
            }
        }
        if (sum <= 0.0) {
            return probs.clone();
        }
        for (int i = 0; i < out.length; i++) {
            out[i] /= sum;
        }
        return out;
    }

    public void reset() {
        counts.clear();
    }
}
