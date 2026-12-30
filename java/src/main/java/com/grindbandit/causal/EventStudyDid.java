package com.grindbandit.causal;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Dynamic event-study Difference-in-Differences estimator computing period-by-period
 * treatment effects relative to a reference pre-treatment period.
 */
public final class EventStudyDid {

    public static final class EventStudyResult {
        public final Map<Integer, Double> effectsByEventTime;
        public final Map<Integer, Double> stdErrorsByEventTime;
        public final int referenceTime;
        public final double preTrendMaxAbsEffect;

        public EventStudyResult(
                Map<Integer, Double> effectsByEventTime,
                Map<Integer, Double> stdErrorsByEventTime,
                int referenceTime,
                double preTrendMaxAbsEffect) {
            this.effectsByEventTime = effectsByEventTime;
            this.stdErrorsByEventTime = stdErrorsByEventTime;
            this.referenceTime = referenceTime;
            this.preTrendMaxAbsEffect = preTrendMaxAbsEffect;
        }
    }

    private EventStudyDid() {}

    public static EventStudyResult estimate(
            int[] eventTime, int[] treated, double[] outcome, int referenceTime) {
        int n = outcome.length;
        Map<Integer, double[]> treatedStats = new LinkedHashMap<>();
        Map<Integer, double[]> controlStats = new LinkedHashMap<>();

        for (int i = 0; i < n; i++) {
            Map<Integer, double[]> target = treated[i] == 1 ? treatedStats : controlStats;
            double[] st = target.computeIfAbsent(eventTime[i], k -> new double[3]);
            st[0] += 1.0;
            st[1] += outcome[i];
            st[2] += outcome[i] * outcome[i];
        }

        double refDiff = diffMean(treatedStats.get(referenceTime), controlStats.get(referenceTime));
        double refVar = diffVar(treatedStats.get(referenceTime), controlStats.get(referenceTime));

        Map<Integer, Double> effects = new LinkedHashMap<>();
        Map<Integer, Double> ses = new LinkedHashMap<>();
        double preMax = 0.0;

        for (Integer t : treatedStats.keySet()) {
            if (!controlStats.containsKey(t)) continue;
            if (t == referenceTime) {
                effects.put(t, 0.0);
                ses.put(t, 0.0);
                continue;
            }
            double d = diffMean(treatedStats.get(t), controlStats.get(t)) - refDiff;
            double v = diffVar(treatedStats.get(t), controlStats.get(t)) + refVar;
            effects.put(t, d);
            ses.put(t, Math.sqrt(Math.max(0.0, v)));
            if (t < 0 && Math.abs(d) > preMax) {
                preMax = Math.abs(d);
            }
        }
        return new EventStudyResult(effects, ses, referenceTime, preMax);
    }

    private static double diffMean(double[] t, double[] c) {
        if (t == null || c == null || t[0] == 0.0 || c[0] == 0.0) return 0.0;
        return (t[1] / t[0]) - (c[1] / c[0]);
    }

    private static double diffVar(double[] t, double[] c) {
        if (t == null || c == null) return 0.0;
        return meanVar(t) + meanVar(c);
    }

    private static double meanVar(double[] s) {
        double n = s[0];
        if (n <= 1.0) return 0.0;
        double mean = s[1] / n;
        double sampleVar = Math.max(0.0, (s[2] - n * mean * mean) / (n - 1.0));
        return sampleVar / n;
    }
}
