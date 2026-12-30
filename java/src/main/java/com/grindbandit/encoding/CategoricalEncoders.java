package com.grindbandit.encoding;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Deterministic categorical encoders: frequency encoding, smoothed target
 * encoding, and signed feature hashing (the hashing trick).
 */
public final class CategoricalEncoders {

    private CategoricalEncoders() {}

    public static Map<String, Double> fitFrequencyEncoder(String[] values) {
        Map<String, Integer> counts = new LinkedHashMap<>();
        for (String v : values) {
            counts.merge(v == null ? "<null>" : v, 1, Integer::sum);
        }
        double n = Math.max(1.0, values.length);
        Map<String, Double> out = new LinkedHashMap<>();
        for (Map.Entry<String, Integer> e : counts.entrySet()) {
            out.put(e.getKey(), e.getValue() / n);
        }
        return out;
    }

    public static Map<String, Double> fitTargetEncoder(String[] categories, double[] targets, double smoothing) {
        double globalSum = 0.0;
        for (double t : targets) globalSum += t;
        double globalMean = targets.length > 0 ? globalSum / targets.length : 0.0;

        Map<String, double[]> stats = new LinkedHashMap<>();
        for (int i = 0; i < categories.length; i++) {
            String key = categories[i] == null ? "<null>" : categories[i];
            double[] st = stats.computeIfAbsent(key, k -> new double[2]);
            st[0] += 1.0;
            st[1] += targets[i];
        }
        Map<String, Double> encoded = new LinkedHashMap<>();
        for (Map.Entry<String, double[]> e : stats.entrySet()) {
            double count = e.getValue()[0];
            double sum = e.getValue()[1];
            double val = (sum + smoothing * globalMean) / (count + smoothing);
            encoded.put(e.getKey(), val);
        }
        return encoded;
    }

    public static double[] hashFeatures(String[] tokens, int numBuckets) {
        double[] vec = new double[numBuckets];
        for (String tok : tokens) {
            if (tok == null) continue;
            int h = tok.hashCode();
            int bucket = Math.floorMod(h, numBuckets);
            double sign = ((h >>> 31) == 0) ? 1.0 : -1.0;
            vec[bucket] += sign;
        }
        return vec;
    }
}
