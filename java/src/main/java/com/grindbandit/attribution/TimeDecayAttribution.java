package com.grindbandit.attribution;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Exponential time-decay attribution assigning higher conversion credit to
 * touchpoints occurring closer to the final outcome event.
 */
public final class TimeDecayAttribution {

    private TimeDecayAttribution() {}

    public static Map<String, Double> attribute(List<List<String>> paths, double[] conversions, double halfLifeSteps) {
        double hl = Math.max(1e-6, halfLifeSteps);
        double decay = Math.log(2.0) / hl;
        Map<String, Double> credit = new LinkedHashMap<>();

        for (int i = 0; i < paths.size(); i++) {
            List<String> path = paths.get(i);
            int m = path.size();
            if (m == 0) continue;
            double[] raw = new double[m];
            double sum = 0.0;
            for (int j = 0; j < m; j++) {
                double distanceFromEnd = (m - 1) - j;
                raw[j] = Math.exp(-decay * distanceFromEnd);
                sum += raw[j];
            }
            for (int j = 0; j < m; j++) {
                credit.merge(path.get(j), conversions[i] * (raw[j] / sum), Double::sum);
            }
        }
        return credit;
    }
}
