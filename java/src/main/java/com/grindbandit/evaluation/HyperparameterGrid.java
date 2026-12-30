package com.grindbandit.evaluation;

import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Deterministic Cartesian hyperparameter grid generator for reproducible policy sweeps.
 */
public final class HyperparameterGrid {

    private final Map<String, List<String>> axes = new LinkedHashMap<>();

    public HyperparameterGrid() {
    }

    public HyperparameterGrid addAxis(String name, List<String> values) {
        MathGuards.requireNonBlank(name, "name");
        MathGuards.requireNonEmpty(values, "values");
        axes.put(name, new ArrayList<>(values));
        return this;
    }

    public HyperparameterGrid addDoubles(String name, double... values) {
        MathGuards.requireNonEmpty(values, "values");
        List<String> list = new ArrayList<>(values.length);
        for (double v : values) {
            list.add(Double.toString(v));
        }
        return addAxis(name, list);
    }

    public HyperparameterGrid addInts(String name, int... values) {
        if (values == null || values.length == 0) {
            throw new IllegalArgumentException("values must not be empty");
        }
        List<String> list = new ArrayList<>(values.length);
        for (int v : values) {
            list.add(Integer.toString(v));
        }
        return addAxis(name, list);
    }

    public List<Map<String, String>> expand() {
        List<Map<String, String>> configs = new ArrayList<>();
        configs.add(new LinkedHashMap<>());
        for (Map.Entry<String, List<String>> entry : axes.entrySet()) {
            List<Map<String, String>> next = new ArrayList<>(configs.size() * entry.getValue().size());
            for (Map<String, String> existing : configs) {
                for (String value : entry.getValue()) {
                    Map<String, String> copy = new LinkedHashMap<>(existing);
                    copy.put(entry.getKey(), value);
                    next.add(copy);
                }
            }
            configs = next;
        }
        List<Map<String, String>> immutable = new ArrayList<>(configs.size());
        for (Map<String, String> c : configs) {
            immutable.add(Collections.unmodifiableMap(c));
        }
        return immutable;
    }

    public int totalCombinations() {
        if (axes.isEmpty()) {
            return 0;
        }
        int prod = 1;
        for (List<String> axis : axes.values()) {
            prod *= axis.size();
        }
        return prod;
    }
}
