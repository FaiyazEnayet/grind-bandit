package com.grindbandit.fairness;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Computes inverse-frequency balancing weights across (group, outcome) strata
 * to reduce historical bias during offline policy learning.
 */
public final class FairActionReweighter {

    private FairActionReweighter() {}

    public static double[] computeWeights(String[] groups, int[] outcomes) {
        int n = groups.length;
        if (outcomes.length != n || n == 0) {
            throw new IllegalArgumentException("Groups and outcomes must match and be non-empty");
        }
        Map<String, Integer> gCounts = new LinkedHashMap<>();
        Map<Integer, Integer> yCounts = new LinkedHashMap<>();
        Map<String, Integer> gyCounts = new LinkedHashMap<>();

        for (int i = 0; i < n; i++) {
            String g = groups[i];
            int y = outcomes[i] > 0 ? 1 : 0;
            String gy = g + "|" + y;
            gCounts.merge(g, 1, Integer::sum);
            yCounts.merge(y, 1, Integer::sum);
            gyCounts.merge(gy, 1, Integer::sum);
        }

        double[] weights = new double[n];
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            String g = groups[i];
            int y = outcomes[i] > 0 ? 1 : 0;
            String gy = g + "|" + y;
            double pG = (double) gCounts.get(g) / n;
            double pY = (double) yCounts.get(y) / n;
            double pGY = (double) gyCounts.get(gy) / n;
            weights[i] = (pG * pY) / Math.max(1e-12, pGY);
            sum += weights[i];
        }
        double scale = n / Math.max(1e-12, sum);
        for (int i = 0; i < n; i++) weights[i] *= scale;
        return weights;
    }
}
