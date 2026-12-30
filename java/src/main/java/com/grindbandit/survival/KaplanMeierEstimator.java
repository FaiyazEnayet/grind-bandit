package com.grindbandit.survival;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;

/**
 * Kaplan-Meier non-parametric survival curve estimator with Greenwood
 * standard error bands and median survival time calculation.
 */
public final class KaplanMeierEstimator {

    public static final class CurvePoint {
        public final double time;
        public final int atRisk;
        public final int events;
        public final int censored;
        public final double survivalProbability;
        public final double standardError;

        public CurvePoint(double time, int atRisk, int events, int censored,
                          double survivalProbability, double standardError) {
            this.time = time;
            this.atRisk = atRisk;
            this.events = events;
            this.censored = censored;
            this.survivalProbability = survivalProbability;
            this.standardError = standardError;
        }

        public double lowerCi95() {
            return Math.max(0.0, survivalProbability - 1.96 * standardError);
        }

        public double upperCi95() {
            return Math.min(1.0, survivalProbability + 1.96 * standardError);
        }
    }

    public static final class SurvivalCurve {
        public final List<CurvePoint> points;

        public SurvivalCurve(List<CurvePoint> points) {
            this.points = points;
        }

        public double survivalAt(double t) {
            double s = 1.0;
            for (CurvePoint p : points) {
                if (p.time <= t) s = p.survivalProbability;
                else break;
            }
            return s;
        }

        public double medianSurvivalTime() {
            for (CurvePoint p : points) {
                if (p.survivalProbability <= 0.5) return p.time;
            }
            return Double.POSITIVE_INFINITY;
        }

        public double restrictedMeanSurvivalTime(double horizon) {
            double area = 0.0;
            double prevT = 0.0;
            double prevS = 1.0;
            for (CurvePoint p : points) {
                if (p.time > horizon) break;
                area += prevS * (p.time - prevT);
                prevT = p.time;
                prevS = p.survivalProbability;
            }
            if (prevT < horizon) {
                area += prevS * (horizon - prevT);
            }
            return area;
        }
    }

    private KaplanMeierEstimator() {}

    public static SurvivalCurve fit(double[] durations, boolean[] eventObserved) {
        int n = durations.length;
        if (n == 0 || eventObserved.length != n) {
            throw new IllegalArgumentException("durations and eventObserved must be non-empty and equal length");
        }
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        Arrays.sort(order, Comparator.comparingDouble(i -> durations[i]));

        List<CurvePoint> points = new ArrayList<>();
        int atRisk = n;
        double survival = 1.0;
        double greenwoodSum = 0.0;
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
                survival *= (1.0 - (double) events / atRisk);
                if (atRisk > events) {
                    greenwoodSum += (double) events / ((double) atRisk * (atRisk - events));
                }
                double se = survival * Math.sqrt(Math.max(0.0, greenwoodSum));
                points.add(new CurvePoint(t, atRisk, events, censored, survival, se));
            }
            atRisk -= (events + censored);
        }
        return new SurvivalCurve(points);
    }
}
