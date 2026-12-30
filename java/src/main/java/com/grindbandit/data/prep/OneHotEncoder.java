package com.grindbandit.data.prep;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Deterministic categorical one-hot encoder preserving insertion order with
 * graceful all-zero handling for unseen categories at inference time.
 */
public final class OneHotEncoder {

    private final Map<String, Integer> vocab = new LinkedHashMap<>();
    private final List<String> categories = new ArrayList<>();

    public OneHotEncoder fit(String[] values) {
        for (String v : values) {
            if (v != null && !vocab.containsKey(v)) {
                vocab.put(v, categories.size());
                categories.add(v);
            }
        }
        return this;
    }

    public double[] encode(String value) {
        double[] vec = new double[categories.size()];
        Integer idx = vocab.get(value);
        if (idx != null) vec[idx] = 1.0;
        return vec;
    }

    public double[][] transform(String[] values) {
        double[][] out = new double[values.length][categories.size()];
        for (int i = 0; i < values.length; i++) {
            Integer idx = vocab.get(values[i]);
            if (idx != null) out[i][idx] = 1.0;
        }
        return out;
    }

    public int cardinality() { return categories.size(); }
    public List<String> categories() { return new ArrayList<>(categories); }
}
