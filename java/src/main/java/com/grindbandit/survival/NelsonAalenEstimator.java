package com.grindbandit.survival;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;

/**
 * Nelson-Aalen cumulative hazard estimator for right-censored time-to-event
 * learner churn and retention analysis.
 */
public final class NelsonAalenEstimator {

    public static final class HazardPoint {
        public final double time;
        public final int atRisk;
        public final int events;
        public final double cumulativeHazard;
        public final double variance;

        public HazardPoint(double time, int atRisk, int events, double cumulativeHazard, double variance) {
            this.time = time;
            this.atRisk = atRisk;
            this.events = events;
            this.cumulativeHazard = cumulativeHazard;
            this.variance = variance;
        }
    }

    private NelsonAalenEstimator() {}

    public static List<HazardPoint> fit(double[] durations, boolean[] eventObserved) {
        int n = durations.length;
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        Arrays.sort(order, Comparator.comparingDouble(i -> durations[i]));

        List<HazardPoint> out = new ArrayList<>();
        int atRisk = n;
        double cumH = 0.0;
        double var = 0.0;
        int i = 0;

        while (i < n) {
            double t = durations[order[i]];
            int events = 0;
            int censored = 0;
            while (i < n && durations[order[i]] == t) {
                if (eventObserved[order[i]]) events++;
                else censored++;
                i++;
            }
            if (events > 0 && atRisk > 0) {
                cumH += (double) events / atRisk;
                var += (double) events / ((double) atRisk * atRisk);
                out.add(new HazardPoint(t, atRisk, events, cumH, var));
            }
            atRisk -= (events + censored);
        }
        return out;
    }

    public static double survivalFromHazard(double cumulativeHazard) {
        return Math.exp(-Math.max(0.0, cumulativeHazard));
    }
}
