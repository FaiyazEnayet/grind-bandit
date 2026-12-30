package com.grindbandit.policies.wrappers;

import java.util.ArrayList;
import java.util.List;

/**
 * Records side-by-side action propensities for a live serving policy and a
 * candidate shadow policy, computing disagreement rate and mean TV distance.
 */
public final class ShadowPolicyLogger {

    public static final class Entry {
        public final int servingAction;
        public final int shadowAction;
        public final double tvDistance;
        public final double importanceRatio;

        public Entry(int servingAction, int shadowAction, double tvDistance, double importanceRatio) {
            this.servingAction = servingAction;
            this.shadowAction = shadowAction;
            this.tvDistance = tvDistance;
            this.importanceRatio = importanceRatio;
        }
    }

    private final List<Entry> entries = new ArrayList<>();

    public void log(int servingAction, double[] servingProbs, int shadowAction, double[] shadowProbs) {
        double l1 = 0.0;
        for (int i = 0; i < servingProbs.length; i++) {
            l1 += Math.abs(servingProbs[i] - shadowProbs[i]);
        }
        double ratio = shadowProbs[servingAction] / Math.max(1e-12, servingProbs[servingAction]);
        entries.add(new Entry(servingAction, shadowAction, 0.5 * l1, ratio));
    }

    public double disagreementRate() {
        if (entries.isEmpty()) return 0.0;
        int diff = 0;
        for (Entry e : entries) {
            if (e.servingAction != e.shadowAction) diff++;
        }
        return (double) diff / entries.size();
    }

    public double meanTvDistance() {
        if (entries.isEmpty()) return 0.0;
        double sum = 0.0;
        for (Entry e : entries) sum += e.tvDistance;
        return sum / entries.size();
    }

    public double maxImportanceRatio() {
        double max = 0.0;
        for (Entry e : entries) max = Math.max(max, e.importanceRatio);
        return max;
    }

    public int count() { return entries.size(); }
}
