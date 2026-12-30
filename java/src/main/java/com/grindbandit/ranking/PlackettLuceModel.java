package com.grindbandit.ranking;

import java.util.HashMap;
import java.util.Map;

/**
 * Plackett-Luce ranking probability model for permutations and top-K slates.
 */
public final class PlackettLuceModel {

    private final double[] worth;

    public PlackettLuceModel(double[] worth) {
        if (worth == null || worth.length == 0) {
            throw new IllegalArgumentException("worth must be non-empty");
        }
        this.worth = worth.clone();
    }

    public double logLikelihood(int[] ranking) {
        double total = 0.0;
        for (int item : ranking) {
            total += Math.max(1e-12, worth[item]);
        }
        double ll = 0.0;
        double remaining = total;
        for (int item : ranking) {
            double w = Math.max(1e-12, worth[item]);
            ll += Math.log(w) - Math.log(Math.max(1e-12, remaining));
            remaining -= w;
        }
        return ll;
    }

    public double probability(int[] ranking) {
        return Math.exp(logLikelihood(ranking));
    }

    public Map<Integer, Double> topOneProbabilities() {
        double sum = 0.0;
        for (double w : worth) sum += Math.max(0.0, w);
        Map<Integer, Double> out = new HashMap<>();
        for (int i = 0; i < worth.length; i++) {
            out.put(i, sum > 0.0 ? Math.max(0.0, worth[i]) / sum : 1.0 / worth.length);
        }
        return out;
    }
}
