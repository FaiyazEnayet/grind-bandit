package com.grindbandit.curriculum;

/**
 * Forecasts future mastery levels under exponential forgetting and simulates
 * scheduled spaced review recovery boosts.
 */
public final class SkillDecayForecaster {

    private SkillDecayForecaster() {}

    public static double projectMastery(
            double currentMastery, double halfLifeDays, double elapsedDays) {
        if (elapsedDays <= 0.0) return currentMastery;
        double hl = Math.max(0.1, halfLifeDays);
        double decay = Math.pow(0.5, elapsedDays / hl);
        return Math.max(0.0, Math.min(1.0, currentMastery * decay));
    }

    public static double daysUntilBelowThreshold(
            double currentMastery, double halfLifeDays, double threshold) {
        if (currentMastery <= threshold) return 0.0;
        if (threshold <= 0.0) return Double.POSITIVE_INFINITY;
        double hl = Math.max(0.1, halfLifeDays);
        return hl * (Math.log(currentMastery / threshold) / Math.log(2.0));
    }

    public static double[] simulateSchedule(
            double initialMastery, double halfLifeDays, int horizonDays, int[] reviewDays, double boost) {
        double[] curve = new double[horizonDays + 1];
        curve[0] = initialMastery;
        double m = initialMastery;
        double hl = halfLifeDays;
        for (int day = 1; day <= horizonDays; day++) {
            m = projectMastery(m, hl, 1.0);
            for (int rd : reviewDays) {
                if (rd == day) {
                    m = Math.min(1.0, m + boost * (1.0 - m));
                    hl *= 1.4;
                }
            }
            curve[day] = m;
        }
        return curve;
    }
}
